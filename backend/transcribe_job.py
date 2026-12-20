"""Local Faster-Whisper (default) and optional Amazon Transcribe segment runner."""

import argparse
from functools import lru_cache
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Optional
import uuid

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from backend import s3_io
from backend.config import Settings, settings

logger = logging.getLogger(__name__)

_BOTO_CONFIG = Config(
    retries={"max_attempts": 5, "mode": "adaptive"},
    connect_timeout=5,
    read_timeout=30,
)

_SENTENCE_END_RE = re.compile(r"[.!?।\u0965…]+[\"'”’\)]*$")
_CLAUSE_END_RE = re.compile(r"[,;:—–]+[\"'”’\)]*$")


class _LazyFramesProxy:
    """Avoid importing cv2 in this module unless an S3 download is actually requested."""

    def ensure_local_video(
        self,
        sid: str,
        cfg: Settings = settings,
        force: bool = False,
    ) -> tuple[Path, float]:
        from backend import frames as frames_mod

        return frames_mod.ensure_local_video(sid, cfg=cfg, force=force)


# Exposed for test patching compatibility without importing cv2 alongside PyAV.
frames = _LazyFramesProxy()


@lru_cache(maxsize=4)
def get_transcribe_client(region_name: str):
    """Return a cached boto3 Transcribe client."""
    return boto3.client("transcribe", region_name=region_name, config=_BOTO_CONFIG)


def _sanitize_job_name(raw_name: str) -> str:
    cleaned = re.sub(r"[^0-9a-zA-Z._-]+", "-", raw_name)
    return cleaned[:200]


class TranscribeAccessDenied(RuntimeError):
    """The cloud transcription service declined this request."""


def _start_and_wait(
    client,
    job_name: str,
    media_uri: str,
    bucket: str,
    output_key: str,
    multi_language: bool,
    language_options: tuple[str, ...] = ("hi-IN", "mr-IN", "en-IN"),
    fallback_language: str = "hi-IN",
    poll_interval_s: float = 5.0,
    timeout_s: float = 1800.0,
) -> None:
    try:
        _start_and_wait_impl(
            client,
            job_name,
            media_uri,
            bucket,
            output_key,
            multi_language,
            language_options,
            fallback_language,
            poll_interval_s,
            timeout_s,
        )
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code in ("AccessDenied", "AccessDeniedException"):
            raise TranscribeAccessDenied("Amazon Transcribe declined the request") from exc
        raise


def _start_and_wait_impl(
    client,
    job_name: str,
    media_uri: str,
    bucket: str,
    output_key: str,
    multi_language: bool,
    language_options: tuple[str, ...] = ("hi-IN", "mr-IN", "en-IN"),
    fallback_language: str = "hi-IN",
    poll_interval_s: float = 5.0,
    timeout_s: float = 1800.0,
) -> None:
    kwargs: dict[str, Any] = {
        "TranscriptionJobName": job_name,
        "Media": {"MediaFileUri": media_uri},
        "MediaFormat": "mp4",
        "OutputBucketName": bucket,
        "OutputKey": output_key,
    }
    if multi_language and len(language_options) > 1:
        kwargs["IdentifyMultipleLanguages"] = True
        kwargs["LanguageOptions"] = list(language_options)
    else:
        kwargs["LanguageCode"] = fallback_language

    client.start_transcription_job(**kwargs)
    deadline = time.monotonic() + max(1.0, float(timeout_s))

    while True:
        resp = client.get_transcription_job(TranscriptionJobName=job_name)
        job = resp["TranscriptionJob"]
        status = job["TranscriptionJobStatus"]
        if status == "COMPLETED":
            return
        if status == "FAILED":
            reason = job.get("FailureReason", "Unknown Transcribe failure")
            raise RuntimeError(f"Transcription job {job_name} failed: {reason}")
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Transcription job {job_name} timed out after {timeout_s:.0f}s (status={status})"
            )
        time.sleep(poll_interval_s)


def _split_words_into_segments(
    words_stream: list[dict[str, Any]],
    max_gap: float = 0.8,
    max_duration_s: float = 10.0,
    max_words: int = 24,
) -> list[dict[str, Any]]:
    """Group timed words into cue-sized utterances by pauses, sentence endings, and length caps."""
    if not words_stream:
        return []

    segments: list[dict[str, Any]] = []
    current_words: list[dict[str, Any]] = [words_stream[0]]

    for word in words_stream[1:]:
        prev = current_words[-1]
        gap = word["s"] - prev["e"]
        cur_duration = word["e"] - current_words[0]["s"]
        prev_duration = prev["e"] - current_words[0]["s"]
        prev_text = prev["t"]

        pause_break = gap > max_gap
        sentence_break = (
            bool(_SENTENCE_END_RE.search(prev_text))
            and (len(current_words) >= 3 or prev_duration >= 1.5)
        )
        clause_break = (
            bool(_CLAUSE_END_RE.search(prev_text))
            and (prev_duration >= max_duration_s * 0.7 or len(current_words) >= max_words - 4)
        )
        length_break = len(current_words) >= max_words or cur_duration > max_duration_s

        if pause_break or sentence_break or clause_break or length_break:
            segments.append(_build_segment(len(segments) + 1, current_words))
            current_words = [word]
        else:
            current_words.append(word)

    if current_words:
        segments.append(_build_segment(len(segments) + 1, current_words))

    return segments


def to_segments(
    raw: dict[str, Any],
    max_gap: float = 0.8,
    max_duration_s: float = 10.0,
    max_words: int = 24,
) -> list[dict[str, Any]]:
    """Group Transcribe pronunciation/punctuation items into cue-sized utterance segments."""
    items = raw.get("results", {}).get("items", [])
    words_stream: list[dict[str, Any]] = []

    for item in items:
        item_type = item.get("type")
        alts = item.get("alternatives") or []
        if not alts:
            continue
        token = (alts[0].get("content") or "").strip()
        if not token:
            continue

        if item_type == "punctuation":
            # Attach sentence/clause punctuation to preceding word so fast speech still splits cleanly.
            if words_stream:
                words_stream[-1]["t"] = f"{words_stream[-1]['t']}{token}"
            continue

        if item_type != "pronunciation":
            continue
        start_str = item.get("start_time")
        end_str = item.get("end_time")
        if start_str is None or end_str is None:
            continue
        words_stream.append(
            {
                "t": token,
                "s": round(float(start_str), 2),
                "e": round(float(end_str), 2),
            }
        )

    return _split_words_into_segments(
        words_stream,
        max_gap=max_gap,
        max_duration_s=max_duration_s,
        max_words=max_words,
    )


def _build_segment(seg_id: int, words: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "id": seg_id,
        "start": round(words[0]["s"], 2),
        "end": round(words[-1]["e"], 2),
        "text": " ".join(w["t"] for w in words),
        "words": words,
    }


def _transcribe_cloud_session(
    sid: str,
    force: bool = False,
    cfg: Settings = settings,
    poll_interval_s: float = 5.0,
) -> list[dict[str, Any]]:
    """Run Amazon Transcribe (with configurable languages) and return cached or fresh segments."""
    seg_key = s3_io.segments_key(sid)
    raw_key = s3_io.raw_transcript_key(sid)

    if not force:
        cached_segments = s3_io.get_json(seg_key, cfg=cfg)
        if isinstance(cached_segments, list):
            logger.info("Using cached segments for sid=%s (%d segments)", sid, len(cached_segments))
            return cached_segments

    raw_data = None if force else s3_io.get_json(raw_key, cfg=cfg)
    if raw_data is None:
        bucket = cfg.require_bucket()
        media_uri = f"s3://{bucket}/{s3_io.video_key(sid)}"
        client = get_transcribe_client(cfg.aws_region)
        stamp = f"{int(time.time())}-{uuid.uuid4().hex[:8]}"

        language_options = cfg.transcribe_languages
        fallback_language = cfg.transcribe_fallback_language

        if len(language_options) == 1:
            single_lang = language_options[0]
            single_job = _sanitize_job_name(f"andaaz-{sid}-{single_lang}-{stamp}")
            logger.info(
                "Starting single-language Transcribe job %s (%s) for %s",
                single_job,
                single_lang,
                media_uri,
            )
            _start_and_wait(
                client,
                job_name=single_job,
                media_uri=media_uri,
                bucket=bucket,
                output_key=raw_key,
                multi_language=False,
                language_options=language_options,
                fallback_language=single_lang,
                poll_interval_s=poll_interval_s,
                timeout_s=cfg.transcribe_timeout_s,
            )
        else:
            multi_job = _sanitize_job_name(f"andaaz-{sid}-multi-{stamp}")
            try:
                logger.info(
                    "Starting multi-language Transcribe job %s (%s) for %s",
                    multi_job,
                    ",".join(language_options),
                    media_uri,
                )
                _start_and_wait(
                    client,
                    job_name=multi_job,
                    media_uri=media_uri,
                    bucket=bucket,
                    output_key=raw_key,
                    multi_language=True,
                    language_options=language_options,
                    fallback_language=fallback_language,
                    poll_interval_s=poll_interval_s,
                    timeout_s=cfg.transcribe_timeout_s,
                )
            except TranscribeAccessDenied:
                raise
            except (ClientError, RuntimeError) as exc:
                logger.warning(
                    "Multi-language Transcribe failed (%s); falling back to LanguageCode='%s'",
                    exc,
                    fallback_language,
                )
                fallback_job = _sanitize_job_name(f"andaaz-{sid}-{fallback_language}-{stamp}")
                _start_and_wait(
                    client,
                    job_name=fallback_job,
                    media_uri=media_uri,
                    bucket=bucket,
                    output_key=raw_key,
                    multi_language=False,
                    language_options=language_options,
                    fallback_language=fallback_language,
                    poll_interval_s=poll_interval_s,
                    timeout_s=cfg.transcribe_timeout_s,
                )

        raw_data = s3_io.get_json(raw_key, cfg=cfg)
        if not isinstance(raw_data, dict):
            raise RuntimeError(f"Expected Transcribe output JSON at s3://{bucket}/{raw_key}")

    segments = to_segments(raw_data)
    s3_io.put_json(seg_key, segments, cfg=cfg)
    return segments


@lru_cache(maxsize=2)
def _get_whisper_model(model_size: str):
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "Local transcription requires faster-whisper. Install backend/requirements.txt."
        ) from exc
    return WhisperModel(model_size, device="cpu", compute_type="int8")


def _transcribe_local_in_process(
    video_path: str,
    model_size: str = "small",
    prompt: Optional[str] = None,
    language: str = "",
) -> list[dict[str, Any]]:
    """Run Faster-Whisper inside the current process and emit cue-sized utterance segments."""
    model = _get_whisper_model(model_size)
    kwargs: dict[str, Any] = {
        "word_timestamps": True,
        "vad_filter": True,
    }
    if prompt:
        kwargs["initial_prompt"] = prompt
    if language:
        kwargs["language"] = language

    whisper_segments, _ = model.transcribe(video_path, **kwargs)
    words_stream: list[dict[str, Any]] = []

    for segment in whisper_segments:
        raw_words = [w for w in (segment.words or []) if w.start is not None and w.end is not None]
        if raw_words:
            for word in raw_words:
                token = (word.word or "").strip()
                if not token:
                    continue
                words_stream.append(
                    {
                        "t": token,
                        "s": round(float(word.start), 2),
                        "e": round(float(word.end), 2),
                    }
                )
        elif (segment.text or "").strip():
            # Fallback if word timestamps are missing for a segment
            words_stream.append(
                {
                    "t": segment.text.strip(),
                    "s": round(float(segment.start), 2),
                    "e": round(float(segment.end), 2),
                }
            )

    result = _split_words_into_segments(words_stream, max_gap=0.8, max_duration_s=10.0, max_words=24)
    if not result:
        raise RuntimeError("Local transcription found no speech in the video.")
    return result


def transcribe_local(
    video_path: str,
    model_size: str = "small",
    prompt: Optional[str] = None,
    language: str = "",
) -> list[dict[str, Any]]:
    """Transcribe a local video in an isolated subprocess so PyAV and OpenCV never share a process."""
    if prompt is None:
        prompt = settings.whisper_prompt
    fd, out_json = tempfile.mkstemp(prefix="andaaz_whisper_", suffix=".json")
    os.close(fd)
    try:
        cmd = [
            sys.executable,
            "-m",
            "backend.transcribe_job",
            "--local-file",
            str(video_path),
            "--model-size",
            model_size,
            "--out-json",
            out_json,
        ]
        if prompt:
            cmd.extend(["--prompt", prompt])
        if language:
            cmd.extend(["--language", language])

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"Local Faster-Whisper failed ({proc.returncode}): {err}")

        segments = json.loads(Path(out_json).read_text(encoding="utf-8"))
        if not isinstance(segments, list) or not segments:
            raise RuntimeError("Local transcription found no speech in the video.")
        return segments
    finally:
        try:
            os.unlink(out_json)
        except OSError:
            pass


def _transcribe_local_session(
    sid: str,
    force: bool,
    cfg: Settings,
    local_video_path: Optional[Path | str] = None,
) -> list[dict[str, Any]]:
    seg_key = s3_io.segments_key(sid)
    if not force:
        cached_segments = s3_io.get_json(seg_key, cfg=cfg)
        if isinstance(cached_segments, list):
            logger.info("Using cached segments for sid=%s (%d segments)", sid, len(cached_segments))
            return cached_segments

    if local_video_path is not None and Path(local_video_path).exists():
        video_path = Path(local_video_path)
    else:
        video_path, _ = frames.ensure_local_video(sid, cfg=cfg, force=force)
    segments = transcribe_local(
        str(video_path),
        cfg.whisper_model,
        prompt=cfg.whisper_prompt,
        language=cfg.whisper_language,
    )
    s3_io.put_json(seg_key, segments, cfg=cfg)
    return segments


def transcribe_session(
    sid: str,
    force: bool = False,
    cfg: Settings = settings,
    poll_interval_s: float = 5.0,
    local_video_path: Optional[Path | str] = None,
) -> list[dict[str, Any]]:
    """Transcribe a session video using local Faster-Whisper (default) or optional AWS Transcribe."""
    if cfg.transcribe_provider == "local":
        logger.info("Transcribing sid=%s locally with Faster-Whisper (%s)", sid, cfg.whisper_model)
        return _transcribe_local_session(
            sid,
            force=force,
            cfg=cfg,
            local_video_path=local_video_path,
        )

    try:
        return _transcribe_cloud_session(sid, force=force, cfg=cfg, poll_interval_s=poll_interval_s)
    except TranscribeAccessDenied:
        logger.warning("Amazon Transcribe unavailable for sid=%s; using local Faster-Whisper", sid)
        if local_video_path is not None and Path(local_video_path).exists():
            video_path = Path(local_video_path)
        else:
            video_path, _ = frames.ensure_local_video(sid, cfg=cfg, force=force)
        segments = transcribe_local(
            str(video_path),
            cfg.whisper_model,
            prompt=cfg.whisper_prompt,
            language=cfg.whisper_language,
        )
        s3_io.put_json(s3_io.segments_key(sid), segments, cfg=cfg)
        return segments


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description="Transcribe a session video in S3 or run isolated Faster-Whisper on a local file."
    )
    parser.add_argument("--sid", help="Session ID in S3 (videos/{sid}/raw.mp4)")
    parser.add_argument("--force", action="store_true", help="Ignore cached transcript/segments")
    parser.add_argument("--local-file", help="Internal mode: transcribe local video path without cv2")
    parser.add_argument("--model-size", default=settings.whisper_model, help="Whisper model size")
    parser.add_argument("--prompt", default="", help="Optional Whisper initial prompt")
    parser.add_argument("--language", default="", help="Optional Whisper language code (e.g. hi)")
    parser.add_argument("--out-json", help="Output path for --local-file JSON segments")
    args = parser.parse_args()

    try:
        if args.local_file:
            segments = _transcribe_local_in_process(
                args.local_file,
                model_size=args.model_size,
                prompt=args.prompt or None,
                language=args.language,
            )
            if args.out_json:
                Path(args.out_json).write_text(
                    json.dumps(segments, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            else:
                print(json.dumps(segments, ensure_ascii=False, indent=2))
            return 0

        if not args.sid:
            parser.error("Provide --sid <session_id> or --local-file <path>.")

        segments = transcribe_session(args.sid, force=args.force)
        for seg in segments:
            print(f"[{seg['start']:.2f} -> {seg['end']:.2f}] {seg['text']}")
        return 0
    except (ClientError, RuntimeError, TimeoutError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
