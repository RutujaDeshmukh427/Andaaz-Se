"""Amazon S3 storage helpers for videos, transcripts, frames, and recipes."""

from functools import lru_cache
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Optional

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from backend.config import Settings, settings

_SAFE_SID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

_BOTO_CONFIG = Config(
    retries={"max_attempts": 5, "mode": "adaptive"},
    connect_timeout=5,
    read_timeout=30,
    max_pool_connections=50,
)


def validate_sid(sid: str) -> str:
    """Validate that a session ID contains only safe characters."""
    if not _SAFE_SID_RE.match(sid):
        raise ValueError(f"Invalid session ID format: {sid!r}")
    return sid


@lru_cache(maxsize=4)
def get_s3_client(region_name: str):
    """Return a cached, thread-safe boto3 S3 client for the target region."""
    return boto3.client("s3", region_name=region_name, config=_BOTO_CONFIG)


def _client(cfg: Settings = settings):
    return get_s3_client(cfg.aws_region)


def video_key(sid: str) -> str:
    return f"videos/{validate_sid(sid)}/raw.mp4"


def raw_transcript_key(sid: str) -> str:
    return f"transcripts/{validate_sid(sid)}/raw.json"


def segments_key(sid: str) -> str:
    return f"transcripts/{validate_sid(sid)}/segments.json"


def frame_key(sid: str, mm_ss: str) -> str:
    safe_name = Path(mm_ss).name
    if safe_name != mm_ss or ".." in mm_ss or not mm_ss:
        raise ValueError(f"Invalid frame filename: {mm_ss!r}")
    return f"frames/{validate_sid(sid)}/{safe_name}.jpg"


def recipe_key(sid: str) -> str:
    return f"recipes/{validate_sid(sid)}/recipe.json"


def exists(key: str, cfg: Settings = settings) -> bool:
    """Return True if the S3 object exists, False if missing."""
    bucket = cfg.require_bucket()
    try:
        _client(cfg).head_object(Bucket=bucket, Key=key)
        return True
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code in ("404", "NoSuchKey", "NotFound"):
            return False
        raise


def get_json(key: str, cfg: Settings = settings) -> Optional[Any]:
    """Read and parse a JSON object from S3, returning None if not found."""
    bucket = cfg.require_bucket()
    client = _client(cfg)
    try:
        resp = client.get_object(Bucket=bucket, Key=key)
    except client.exceptions.NoSuchKey:
        return None
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code in ("404", "NoSuchKey", "NotFound"):
            return None
        raise
    body = resp["Body"].read().decode("utf-8")
    return json.loads(body)


def put_json(key: str, data: Any, cfg: Settings = settings) -> None:
    """Serialize data as UTF-8 JSON and write it to S3."""
    bucket = cfg.require_bucket()
    payload = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
    _client(cfg).put_object(
        Bucket=bucket,
        Key=key,
        Body=payload,
        ContentType="application/json; charset=utf-8",
    )


def upload_file(
    local_path: str | Path,
    key: str,
    content_type: Optional[str] = None,
    cfg: Settings = settings,
) -> None:
    """Upload a local file to S3."""
    bucket = cfg.require_bucket()
    extra_args = {"ContentType": content_type} if content_type else None
    _client(cfg).upload_file(
        str(local_path),
        bucket,
        key,
        ExtraArgs=extra_args,
    )


def download_file(key: str, local_path: str | Path, cfg: Settings = settings) -> Path:
    """Atomically download an S3 object to local_path, creating parent directories if needed."""
    bucket = cfg.require_bucket()
    target = Path(local_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    os.close(fd)
    try:
        _client(cfg).download_file(bucket, key, tmp_name)
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


def list_sessions(cfg: Settings = settings) -> list[dict[str, Any]]:
    """List uploaded video sessions and whether each has a completed recipe in S3."""
    bucket = cfg.require_bucket()
    client = _client(cfg)
    paginator = client.get_paginator("list_objects_v2")

    sessions: dict[str, dict[str, Any]] = {}
    for page in paginator.paginate(Bucket=bucket, Prefix="videos/"):
        for obj in page.get("Contents", []):
            parts = obj["Key"].split("/")
            if len(parts) == 3 and parts[2] == "raw.mp4":
                sid = parts[1]
                sessions[sid] = {
                    "sid": sid,
                    "uploaded_at": obj["LastModified"].isoformat(),
                    "size_bytes": obj["Size"],
                    "has_recipe": False,
                }

    for page in paginator.paginate(Bucket=bucket, Prefix="recipes/"):
        for obj in page.get("Contents", []):
            parts = obj["Key"].split("/")
            if len(parts) == 3 and parts[2] == "recipe.json":
                sid = parts[1]
                entry = sessions.setdefault(
                    sid,
                    {
                        "sid": sid,
                        "uploaded_at": obj["LastModified"].isoformat(),
                        "size_bytes": 0,
                    },
                )
                entry["has_recipe"] = True
                entry["recipe_updated_at"] = obj["LastModified"].isoformat()

    return sorted(
        sessions.values(),
        key=lambda item: item.get("uploaded_at", ""),
        reverse=True,
    )
