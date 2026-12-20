"""Thread- and process-safe file-backed job store for pipeline progress and tool traces."""

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import logging
import os
from pathlib import Path
import re
import tempfile
import threading
from typing import Any, Iterator, Optional, Union

from backend.schemas import JobStage

logger = logging.getLogger(__name__)

_ACTIVE_STAGES = frozenset({"uploaded", "transcribing", "analyzing", "writing"})
_SAFE_SID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def _default_state_dir() -> Path:
    configured = os.environ.get("JOB_STATE_DIR", "").strip()
    if configured:
        return Path(configured)
    return Path(tempfile.gettempdir()) / "andaaz_se_jobs"


class JobStore:
    """File-backed store mapping session IDs to stage, error, and tool trace history."""

    def __init__(self, state_dir: Optional[Union[Path, str]] = None) -> None:
        self._lock = threading.Lock()
        self._state_dir = Path(state_dir) if state_dir is not None else _default_state_dir()

    def _job_path(self, sid: str) -> Optional[Path]:
        if not _SAFE_SID_RE.match(sid):
            return None
        return self._state_dir / f"{sid}.json"

    @contextmanager
    def _locked(self, sid: str) -> Iterator[None]:
        """Serialize access across both threads and separate OS processes."""
        with self._lock:
            if not _SAFE_SID_RE.match(sid):
                yield
                return
            self._state_dir.mkdir(parents=True, exist_ok=True)
            lock_path = self._state_dir / f".{sid}.lock"
            with lock_path.open("a+", encoding="utf-8") as lock_file:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _read_entry(self, sid: str) -> Optional[dict[str, Any]]:
        path = self._job_path(sid)
        if path is None or not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logger.warning("Could not read job state file for sid=%s", sid)
            return None
        if not isinstance(data, dict) or "stage" not in data:
            return None
        return {
            "stage": data["stage"],
            "error": data.get("error"),
            "trace": list(data.get("trace", [])),
        }

    def _write_entry(self, sid: str, entry: dict[str, Any]) -> None:
        path = self._job_path(sid)
        if path is None:
            return
        self._state_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=self._state_dir, prefix=f".{sid}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
                json.dump(entry, tmp_file, ensure_ascii=False)
            os.replace(tmp_name, path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def init_job(self, sid: str, stage: JobStage = "uploaded") -> None:
        with self._locked(sid):
            self._write_entry(
                sid,
                {
                    "stage": stage,
                    "error": None,
                    "trace": [],
                },
            )

    def try_start_job(self, sid: str, stage: JobStage = "uploaded") -> bool:
        """Atomically transition sid to active state if it is not already active."""
        with self._locked(sid):
            current = self._read_entry(sid)
            if current is not None and current["stage"] in _ACTIVE_STAGES:
                return False
            self._write_entry(
                sid,
                {
                    "stage": stage,
                    "error": None,
                    "trace": [],
                },
            )
            return True

    def set_stage(self, sid: str, stage: JobStage) -> None:
        with self._locked(sid):
            entry = self._read_entry(sid) or {"stage": stage, "error": None, "trace": []}
            entry["stage"] = stage
            if stage != "failed":
                entry["error"] = None
            self._write_entry(sid, entry)
        logger.info("[job:%s] stage -> %s", sid, stage)

    def add_trace(self, sid: str, tool: str, summary: str) -> None:
        timestamp = datetime.now(timezone.utc).isoformat()
        record = {"tool": tool, "summary": summary, "timestamp": timestamp}
        with self._locked(sid):
            entry = self._read_entry(sid) or {"stage": "analyzing", "error": None, "trace": []}
            entry["trace"].append(record)
            self._write_entry(sid, entry)
        logger.info("[trace:%s] %s: %s", sid, tool, summary)

    def fail_job(self, sid: str, error: str) -> None:
        with self._locked(sid):
            entry = self._read_entry(sid) or {"stage": "failed", "error": error, "trace": []}
            entry["stage"] = "failed"
            entry["error"] = error
            self._write_entry(sid, entry)
        logger.error("[job:%s] failed: %s", sid, error)

    def get_status(self, sid: str) -> Optional[dict[str, Any]]:
        with self._locked(sid):
            return self._read_entry(sid)


job_store = JobStore()
