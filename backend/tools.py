"""Strands @tool functions and cue-aware inspection window logic."""

from concurrent.futures import ThreadPoolExecutor
import json
import logging
from pathlib import Path
import re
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

# Module-level session context populated before the Strands agent runs.
SEGMENTS: list[dict[str, Any]] = []
VIDEO_PATH: str = ""
VIDEO_DURATION: float = 0.0
SID: str = ""


def set_session_context(
    sid: str,
    video_path: str | Path,
    duration_s: float,
    segments: list[dict[str, Any]],
) -> None:
    """Bind session inputs for Strands tools before invoking the agent."""
    global SID, VIDEO_PATH, VIDEO_DURATION, SEGMENTS
    SID = sid
    VIDEO_PATH = str(video_path)
    VIDEO_DURATION = float(duration_s)
    SEGMENTS = list(segments)


def clear_session_context() -> None:
    """Reset module-level session context."""
    global SID, VIDEO_PATH, VIDEO_DURATION, SEGMENTS
    SID = ""
    VIDEO_PATH = ""
    VIDEO_DURATION = 0.0
    SEGMENTS = []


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
    sid: str,
    video_path: str,
    duration_s: float,
    segments: list[dict[str, Any]],
    cfg: Settings,
) -> dict[str, Any]:
    segment_id = int(req["segment_id"])
    cue_type = str(req.get("cue_type", "quantity"))
    question = str(req.get("question", "Describe what Dadi does and what the pan looks like."))

    seg, next_seg = _find_segment_and_next(segments, segment_id)
    win_start, win_end = compute_window(seg, next_seg, cue_type, duration_s)

    extracted = frames_mod.extract_window(video_path, win_start, win_end, fps=2)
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

    vision_result = vision.ask(best_frames, seg["text"], question, cfg=cfg)
    chosen_ts, chosen_path = _pick_closest_frame(
        best_frames,
        vision_result.get("best_frame_ts", best_frames[0][0]),
    )
    mm_ss = _format_mm_ss(chosen_ts)
    ref_key = s3_io.frame_key(sid, mm_ss)
    s3_io.upload_file(chosen_path, ref_key, content_type="image/jpeg", cfg=cfg)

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


@tool
def get_transcript() -> str:
    """Return timestamped transcript lines formatted as '[id] start-end text'."""
    if not SEGMENTS:
        if SID:
            job_store.add_trace(SID, "get_transcript", "Returned 0 transcript segments")
        return "No transcript segments available."

    lines = [
        f"[{seg['id']}] {float(seg['start']):.2f}-{float(seg['end']):.2f} {seg['text']}"
        for seg in SEGMENTS
    ]
    if SID:
        job_store.add_trace(
            SID,
            "get_transcript",
            f"Loaded {len(SEGMENTS)} transcript segments",
        )
    return "\n".join(lines)


@tool
def inspect_moments(requests_json: str) -> str:
    """Inspect video windows in parallel for a JSON list of {segment_id, cue_type, question}."""
    try:
        requests = json.loads(requests_json)
    except json.JSONDecodeError as exc:
        return json.dumps({"error": f"Invalid requests_json: {exc}"})

    if not isinstance(requests, list) or not requests:
        return json.dumps({"error": "requests_json must be a non-empty JSON list"})

    sid = SID
    video_path = VIDEO_PATH
    duration_s = VIDEO_DURATION
    segments = list(SEGMENTS)

    if not sid or not video_path:
        return json.dumps({"error": "Session context is not initialized"})

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = [
            executor.submit(
                _inspect_single_request,
                req,
                sid,
                video_path,
                duration_s,
                segments,
                settings,
            )
            for req in requests
        ]
        for req, future in zip(requests, futures):
            try:
                results.append(future.result())
            except Exception as exc:
                logger.exception("Failed inspecting moment req=%s", req)
                results.append(
                    {
                        "segment_id": req.get("segment_id"),
                        "cue_type": req.get("cue_type"),
                        "error": str(exc),
                        "confidence": "low",
                        "why_uncertain": str(exc),
                    }
                )

    low_count = sum(1 for r in results if r.get("confidence") == "low")
    job_store.add_trace(
        sid,
        "inspect_moments",
        f"Inspected {len(results)} moments ({low_count} low-confidence)",
    )
    return json.dumps(results, ensure_ascii=False, indent=2)


@tool
def save_recipe(recipe_json: str) -> str:
    """Validate recipe JSON against the schema and save it to S3."""
    sid = SID
    if not sid:
        return "error: session context is not initialized"

    cleaned = recipe_json.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        recipe = Recipe.model_validate_json(cleaned)
    except ValidationError as exc:
        job_store.add_trace(sid, "save_recipe", f"Schema validation failed: {exc.error_count()} errors")
        return f"validation error: {exc}"

    job_store.set_stage(sid, "writing")
    key = s3_io.recipe_key(sid)
    s3_io.put_json(key, recipe.model_dump(exclude_none=True), cfg=settings)
    job_store.add_trace(
        sid,
        "save_recipe",
        f"Saved '{recipe.dish}' with {len(recipe.steps)} steps to {key}",
    )
    return "saved"
