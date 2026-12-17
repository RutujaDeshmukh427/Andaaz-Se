"""Thread-safe in-memory job store for tracking session pipeline progress and tool traces."""

from datetime import datetime, timezone
import logging
import threading
from typing import Any, Optional

from backend.schemas import JobStage

logger = logging.getLogger(__name__)


class JobStore:
    """In-memory store mapping session IDs to stage, error, and tool trace history."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def init_job(self, sid: str, stage: JobStage = "uploaded") -> None:
        with self._lock:
            self._jobs[sid] = {
                "stage": stage,
                "error": None,
                "trace": [],
            }

    def set_stage(self, sid: str, stage: JobStage) -> None:
        with self._lock:
            entry = self._jobs.setdefault(
                sid,
                {"stage": stage, "error": None, "trace": []},
            )
            entry["stage"] = stage
            if stage != "failed":
                entry["error"] = None
        logger.info("[job:%s] stage -> %s", sid, stage)

    def add_trace(self, sid: str, tool: str, summary: str) -> None:
        timestamp = datetime.now(timezone.utc).isoformat()
        record = {"tool": tool, "summary": summary, "timestamp": timestamp}
        with self._lock:
            entry = self._jobs.setdefault(
                sid,
                {"stage": "analyzing", "error": None, "trace": []},
            )
            entry["trace"].append(record)
        logger.info("[trace:%s] %s: %s", sid, tool, summary)

    def fail_job(self, sid: str, error: str) -> None:
        with self._lock:
            entry = self._jobs.setdefault(
                sid,
                {"stage": "failed", "error": error, "trace": []},
            )
            entry["stage"] = "failed"
            entry["error"] = error
        logger.error("[job:%s] failed: %s", sid, error)

    def get_status(self, sid: str) -> Optional[dict[str, Any]]:
        with self._lock:
            entry = self._jobs.get(sid)
            if entry is None:
                return None
            return {
                "stage": entry["stage"],
                "error": entry["error"],
                "trace": list(entry["trace"]),
            }


job_store = JobStore()
