"""Strands @tool functions and cue-aware inspection window logic."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import re
import tempfile
import threading
from typing import Any, Optional

from pydantic import ValidationError
from strands import tool

from backend import frames as frames_mod
from backend import s3_io
from backend import vision
from backend.config import Settings, settings
from backend.jobs import job_store
from backend.schemas import Recipe

logger = logging.getLogger(__name__)


@dataclass
class SessionContext:
    """Isolated per-run context shared across one Strands Agent invocation's tools."""

    sid: str = ""
    video_path: str = ""
    duration_s: float = 0.0
    segments: list[dict[str, Any]] = field(default_factory=list)
    cfg: Settings = field(default_factory=lambda: settings)
    allowed_frames: set[str] = field(default_factory=set)
    inspect_calls: int = 0
    max_inspect_calls: int = 4
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def register_frame(self, key: str) -> None:
        with self._lock:
            self.allowed_frames.add(key)

    def has_frame(self, key: str) -> bool:
        with self._lock:
            return key in self.allowed_frames


# Module-level default context retained for direct tool calls / unit tests.
_DEFAULT_CTX = SessionContext()
SEGMENTS: list[dict[str, Any]] = []
VIDEO_PATH: str = ""
VIDEO_DURATION: float = 0.0
SID: str = ""


def set_session_context(
    sid: str,
    video_path: str | Path,
    duration_s: float,
    segments: list[dict[str, Any]],
    cfg: Optional[Settings] = None,
) -> None:
    """Bind session inputs on the default context (compatibility helper for CLI/tests)."""
    global SID, VIDEO_PATH, VIDEO_DURATION, SEGMENTS, _DEFAULT_CTX
    SID = sid
    VIDEO_PATH = str(video_path)
    VIDEO_DURATION = float(duration_s)
    SEGMENTS = list(segments)
    _DEFAULT_CTX = SessionContext(
        sid=sid,
        video_path=str(video_path),
        duration_s=float(duration_s),
        segments=list(segments),
        cfg=cfg or settings,
    )


def clear_session_context() -> None:
    """Reset the default module-level session context."""
    global SID, VIDEO_PATH, VIDEO_DURATION, SEGMENTS, _DEFAULT_CTX
    SID = ""
    VIDEO_PATH = ""
    VIDEO_DURATION = 0.0
    SEGMENTS = []
    _DEFAULT_CTX = SessionContext(cfg=settings)


def compute_window(
    seg: dict[str, Any],
    next_seg: Optional[dict[str, Any]],
    cue_type: str,
    duration_s: float,
) -> tuple[float, float]:
    """Compute cue-dependent [start, end] window clamped to [0, video_duration]."""
    seg_start = float(seg["start"])
    seg_end = float(seg["end"])

    if cue_type == "quantity":
        raw_start, raw_end = seg_start - 1.0, seg_end + 3.0
    elif cue_type == "state_before_action":
        raw_start, raw_end = seg_start - 8.0, seg_start + 1.0
    elif cue_type == "state_to_reach":
        if next_seg is not None:
            next_start = float(next_seg["start"])
            raw_start, raw_end = next_start - 6.0, next_start + 1.0
        else:
            raw_start, raw_end = seg_end, seg_end + 7.0
    else:
        raw_start, raw_end = seg_start - 2.0, seg_end + 3.0

    max_dur = max(0.0, float(duration_s))
    clamped_start = max(0.0, min(raw_start, max_dur))
    clamped_end = max(0.0, min(raw_end, max_dur))

    if max_dur > 0.0 and clamped_end <= clamped_start:
        clamped_end = min(max_dur, clamped_start + 1.0)
        if clamped_end <= clamped_start:
            clamped_start = max(0.0, clamped_end - 1.0)

    return round(clamped_start, 2), round(clamped_end, 2)


def _format_mm_ss(ts_seconds: float) -> str:
    total_ms = max(0, int(round(ts_seconds * 1000)))
    total_seconds, millis = divmod(total_ms, 1000)
    minutes, seconds = divmod(total_seconds, 60)
    return f"{minutes:02d}_{seconds:02d}_{millis:03d}"


def _pick_closest_frame(
    best_frames: list[tuple[float, str]],
    target_ts: Any,
) -> tuple[float, str]:
    try:
        target = float(target_ts)
    except (TypeError, ValueError):
        return best_frames[0]
    return min(best_frames, key=lambda pair: abs(pair[0] - target))


def _find_segment_and_next(
    segments: list[dict[str, Any]],
    segment_id: int,
) -> tuple[dict[str, Any], Optional[dict[str, Any]]]:
    for idx, seg in enumerate(segments):
        if int(seg["id"]) == int(segment_id):
            next_seg = segments[idx + 1] if idx + 1 < len(segments) else None
            return seg, next_seg
    raise ValueError(f"Unknown segment_id={segment_id}")


def _inspect_single_request(
    req: dict[str, Any],
    ctx: SessionContext,
) -> dict[str, Any]:
    raw_seg_id = req["segment_id"]
    try:
        segment_id = int(raw_seg_id)
    except (TypeError, ValueError) as exc:
        valid_ids = [s.get("id") for s in ctx.segments]
        raise ValueError(
            f"Invalid segment_id={raw_seg_id!r}. Pass the integer [id] from get_transcript "
            f"(valid IDs: {valid_ids}), NOT the session ID string."
        ) from exc
    cue_type = str(req.get("cue_type", "quantity"))
    question = str(req.get("question", "Describe what Dadi does and what the pan looks like."))

    seg, next_seg = _find_segment_and_next(ctx.segments, segment_id)
    win_start, win_end = compute_window(seg, next_seg, cue_type, ctx.duration_s)

    base_tmp = ctx.cfg.video_cache_dir / "windows"
    base_tmp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="win_", dir=str(base_tmp)) as tmp_dir:
        extracted = frames_mod.extract_window(
            ctx.video_path,
            win_start,
            win_end,
            fps=2,
            out_dir=tmp_dir,
            cfg=ctx.cfg,
        )
        best_frames = frames_mod.pick_best(extracted, k=4)
        if not best_frames:
            return {
                "segment_id": segment_id,
                "cue_type": cue_type,
                "window": [win_start, win_end],
                "reference_frame": None,
                "confidence": "low",
                "why_uncertain": "no frames extracted in window",
            }

        vision_result = vision.ask(best_frames, seg["text"], question, cfg=ctx.cfg)
        chosen_ts, chosen_path = _pick_closest_frame(
            best_frames,
            vision_result.get("best_frame_ts", best_frames[0][0]),
        )
        mm_ss = _format_mm_ss(chosen_ts)
        ref_key = s3_io.frame_key(ctx.sid, mm_ss)
        s3_io.upload_file(chosen_path, ref_key, content_type="image/jpeg", cfg=ctx.cfg)
        ctx.register_frame(ref_key)

    return {
        "segment_id": segment_id,
        "cue_type": cue_type,
        "window": [win_start, win_end],
        "reference_frame": ref_key,
        "observation": vision_result.get("observation"),
        "gesture_or_tool": vision_result.get("gesture_or_tool"),
        "quantity_estimate": vision_result.get("quantity_estimate"),
        "visual_state": vision_result.get("visual_state"),
        "best_frame_ts": chosen_ts,
        "confidence": vision_result.get("confidence", "low"),
        "why_uncertain": vision_result.get("why_uncertain"),
    }


def _get_transcript_impl(ctx: SessionContext) -> str:
    if not ctx.segments:
        if ctx.sid:
            job_store.add_trace(ctx.sid, "get_transcript", "Returned 0 transcript segments")
        return "No transcript segments available."

    lines = [
        f"[{seg['id']}] {float(seg['start']):.2f}-{float(seg['end']):.2f} {seg['text']}"
        for seg in ctx.segments
    ]
    if ctx.sid:
        job_store.add_trace(
            ctx.sid,
            "get_transcript",
            f"Loaded {len(ctx.segments)} transcript segments",
        )
    return "\n".join(lines)


def _inspect_moments_impl(requests_json: str, ctx: SessionContext) -> str:
    try:
        requests = json.loads(requests_json)
    except json.JSONDecodeError as exc:
        return json.dumps({"error": f"Invalid requests_json: {exc}"})

    if not isinstance(requests, list) or not requests:
        return json.dumps({"error": "requests_json must be a non-empty JSON list"})

    if not ctx.sid or not ctx.video_path:
        return json.dumps({"error": "Session context is not initialized"})

    if ctx.inspect_calls >= ctx.max_inspect_calls:
        return json.dumps(
            {
                "error": (
                    f"inspect_moments limit ({ctx.max_inspect_calls}) reached. "
                    "Proceed to save_recipe using the frames already inspected."
                )
            }
        )
    ctx.inspect_calls += 1

    results: list[Optional[dict[str, Any]]] = [None] * len(requests)
    pending: list[tuple[int, dict[str, Any]]] = []
    for idx, req in enumerate(requests):
        if not isinstance(req, dict):
            results[idx] = {
                "segment_id": None,
                "cue_type": None,
                "error": "Each inspection request must be a JSON object with segment_id.",
                "confidence": "low",
                "why_uncertain": "invalid request entry",
            }
            continue
        if "segment_id" not in req:
            results[idx] = {
                "segment_id": None,
                "cue_type": req.get("cue_type"),
                "error": "Missing required field 'segment_id'.",
                "confidence": "low",
                "why_uncertain": "missing segment_id",
            }
            continue
        pending.append((idx, req))

    if pending:
        with ThreadPoolExecutor(max_workers=6) as executor:
            futures = [
                (idx, req, executor.submit(_inspect_single_request, req, ctx))
                for idx, req in pending
            ]
            for idx, req, future in futures:
                try:
                    results[idx] = future.result()
                except Exception as exc:
                    logger.exception("Failed inspecting moment req=%s", req)
                    results[idx] = {
                        "segment_id": req.get("segment_id"),
                        "cue_type": req.get("cue_type"),
                        "error": str(exc),
                        "confidence": "low",
                        "why_uncertain": str(exc),
                    }

    final_results = [item for item in results if item is not None]
    low_count = sum(1 for r in final_results if r.get("confidence") == "low")
    job_store.add_trace(
        ctx.sid,
        "inspect_moments",
        f"Inspected {len(final_results)} moments ({low_count} low-confidence)",
    )
    return json.dumps(final_results, ensure_ascii=False, indent=2)


def _save_recipe_impl(recipe_json: str, ctx: SessionContext) -> str:
    if not ctx.sid:
        return "error: session context is not initialized"

    cleaned = recipe_json.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        recipe = Recipe.model_validate_json(cleaned)
    except ValidationError as exc:
        job_store.add_trace(
            ctx.sid,
            "save_recipe",
            f"Schema validation failed: {exc.error_count()} errors",
        )
        return f"validation error: {exc}"

    expected_prefix = f"frames/{ctx.sid}/"
    for step in recipe.steps:
        ref = step.reference_frame
        if not ref.startswith(expected_prefix) or ".." in ref:
            msg = (
                f"Step {step.n} reference_frame '{ref}' must start with '{expected_prefix}'."
            )
            job_store.add_trace(ctx.sid, "save_recipe", f"Frame validation failed: {msg}")
            return f"validation error: {msg}"
        if not ctx.has_frame(ref):
            msg = (
                f"Step {step.n} reference_frame '{ref}' was not returned by inspect_moments."
            )
            job_store.add_trace(ctx.sid, "save_recipe", f"Frame validation failed: {msg}")
            return f"validation error: {msg}"

    job_store.set_stage(ctx.sid, "writing")
    key = s3_io.recipe_key(ctx.sid)
    s3_io.put_json(key, recipe.model_dump(exclude_none=True), cfg=ctx.cfg)
    job_store.add_trace(
        ctx.sid,
        "save_recipe",
        f"Saved '{recipe.dish}' with {len(recipe.steps)} steps to {key}",
    )
    return "saved"


def create_tools(ctx: SessionContext) -> list[Any]:
    """Create Strands tools bound to an isolated per-session context."""

    @tool
    def get_transcript() -> str:
        """Return timestamped transcript lines formatted as '[id] start-end text'."""
        return _get_transcript_impl(ctx)

    @tool
    def inspect_moments(requests_json: str) -> str:
        """Inspect video windows in parallel.

        Args:
            requests_json: JSON list of objects:
                [{"segment_id": 1, "cue_type": "quantity|state_before_action|state_to_reach", "question": "..."}]
                segment_id MUST be an integer [id] from get_transcript, NOT the session ID.
        """
        return _inspect_moments_impl(requests_json, ctx)

    @tool
    def save_recipe(recipe_json: str) -> str:
        """Validate recipe JSON against the schema and save it to S3."""
        return _save_recipe_impl(recipe_json, ctx)

    return [get_transcript, inspect_moments, save_recipe]


@tool
def get_transcript() -> str:
    """Return timestamped transcript lines formatted as '[id] start-end text'."""
    return _get_transcript_impl(_DEFAULT_CTX)


@tool
def inspect_moments(requests_json: str) -> str:
    """Inspect video windows in parallel.

    Args:
        requests_json: JSON list of objects:
            [{"segment_id": 1, "cue_type": "quantity|state_before_action|state_to_reach", "question": "..."}]
            segment_id MUST be an integer [id] from get_transcript, NOT the session ID.
    """
    return _inspect_moments_impl(requests_json, _DEFAULT_CTX)


@tool
def save_recipe(recipe_json: str) -> str:
    """Validate recipe JSON against the schema and save it to S3."""
    return _save_recipe_impl(recipe_json, _DEFAULT_CTX)
