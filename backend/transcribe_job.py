"""Amazon Transcribe runner and utterance segment parser."""

import argparse
from functools import lru_cache
import logging
import re
import sys
import time
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from backend import s3_io
from backend import frames
from backend.config import Settings, settings

logger = logging.getLogger(__name__)

_BOTO_CONFIG = Config(
    retries={"max_attempts": 5, "mode": "adaptive"},
    connect_timeout=5,
    read_timeout=30,
)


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
) -> None:
    try:
        _start_and_wait_impl(client, job_name, media_uri, bucket, output_key,
                             multi_language, language_options, fallback_language, poll_interval_s)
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

    while True:
        resp = client.get_transcription_job(TranscriptionJobName=job_name)
        job = resp["TranscriptionJob"]
        status = job["TranscriptionJobStatus"]
        if status == "COMPLETED":
            return
        if status == "FAILED":
            reason = job.get("FailureReason", "Unknown Transcribe failure")
            raise RuntimeError(f"Transcription job {job_name} failed: {reason}")
        time.sleep(poll_interval_s)


def to_segments(raw: dict[str, Any], max_gap: float = 0.8) -> list[dict[str, Any]]:
    """Group Transcribe pronunciation items into utterances split by pauses > max_gap."""
    items = raw.get("results", {}).get("items", [])
    words_stream: list[dict[str, Any]] = []

    for item in items:
        if item.get("type") != "pronunciation":
            continue
        start_str = item.get("start_time")
        end_str = item.get("end_time")
        alts = item.get("alternatives") or []
        if start_str is None or end_str is None or not alts:
            continue
        token = (alts[0].get("content") or "").strip()
        if not token:
            continue
        words_stream.append(
            {
                "t": token,
                "s": round(float(start_str), 2),
                "e": round(float(end_str), 2),
            }
        )

    if not words_stream:
        return []

    segments: list[dict[str, Any]] = []
    current_words: list[dict[str, Any]] = [words_stream[0]]

    for word in words_stream[1:]:
        gap = word["s"] - current_words[-1]["e"]
        if gap > max_gap:
            segments.append(_build_segment(len(segments) + 1, current_words))
            current_words = [word]
        else:
            current_words.append(word)

    if current_words:
        segments.append(_build_segment(len(segments) + 1, current_words))

    return segments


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
        stamp = int(time.time())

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
        raise RuntimeError("Local transcription requires faster-whisper. Install backend/requirements.txt.") from exc
    return WhisperModel(model_size, device="cpu", compute_type="int8")


def transcribe_local(video_path: str, model_size: str = "small") -> list[dict[str, Any]]:
    """Transcribe a local video and return the same segments as Amazon Transcribe."""
    model = _get_whisper_model(model_size)
    segments, _ = model.transcribe(
        video_path,
        word_timestamps=True,
        vad_filter=True,
        initial_prompt="Gajar ka halwa, desi ghee, doodh, cheeni, elaichi, thoda sa, ek chutki.",
    )
    items = []
    for segment in segments:
        words = [w for w in (segment.words or []) if w.start is not None and w.end is not None]
        if not words and segment.text.strip():
            items.append({"type": "pronunciation", "start_time": segment.start,
                          "end_time": segment.end, "alternatives": [{"content": segment.text.strip()}]})
        for word in words:
            items.append({"type": "pronunciation", "start_time": word.start,
                          "end_time": word.end, "alternatives": [{"content": word.word.strip()}]})
    result = to_segments({"results": {"items": items}})
    if not result:
        raise RuntimeError("Local transcription found no speech in the video.")
    return result


def transcribe_session(
    sid: str,
    force: bool = False,
    cfg: Settings = settings,
    poll_interval_s: float = 5.0,
) -> list[dict[str, Any]]:
    """Use cached/cloud transcription, falling back locally if Transcribe is denied."""
    try:
        return _transcribe_cloud_session(sid, force=force, cfg=cfg, poll_interval_s=poll_interval_s)
    except TranscribeAccessDenied:
        logger.warning("Amazon Transcribe unavailable for sid=%s; using local Faster-Whisper", sid)
        video_path, _ = frames.ensure_local_video(sid, cfg=cfg)
        segments = transcribe_local(str(video_path), cfg.whisper_model)
        s3_io.put_json(s3_io.segments_key(sid), segments, cfg=cfg)
        return segments


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Transcribe an uploaded session video in S3.")
    parser.add_argument("--sid", required=True, help="Session ID in S3 (videos/{sid}/raw.mp4)")
    parser.add_argument("--force", action="store_true", help="Ignore cached transcript/segments")
    args = parser.parse_args()

    try:
        segments = transcribe_session(args.sid, force=args.force)
        for seg in segments:
            print(f"[{seg['start']:.2f} -> {seg['end']:.2f}] {seg['text']}")
        return 0
    except (ClientError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
