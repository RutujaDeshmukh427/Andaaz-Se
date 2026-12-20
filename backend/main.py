"""FastAPI server for the Andaaz Se video-to-recipe backend pipeline."""

import logging
import re
from typing import Any

from botocore.exceptions import BotoCoreError, ClientError
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from backend import agent, s3_io
from backend.config import settings
from backend.jobs import job_store
from backend.schemas import JobStatusResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

_SID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

app = FastAPI(title="Andaaz Se Pipeline API", version="1.0.0")

allowed_origins = list(
    {
        settings.frontend_origin,
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    }
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _validate_sid(sid: str) -> str:
    if not _SID_RE.match(sid):
        raise HTTPException(status_code=400, detail="Invalid session ID format.")
    return sid


def _run_pipeline_bg(sid: str, force: bool) -> None:
    try:
        agent.run_pipeline(sid, force=force, cfg=settings, job_already_started=True)
    except Exception:
        # Failure state and error message are already recorded in job_store.
        logger.exception("Background pipeline error for sid=%s", sid)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "aws_region": settings.aws_region,
        "bedrock_region": settings.bedrock_region,
        "s3_bucket_configured": bool(settings.s3_bucket),
        "bedrock_provider": settings.bedrock_provider,
        "transcribe_provider": settings.transcribe_provider,
    }


@app.post("/process/{sid}")
def process_video(
    sid: str,
    background_tasks: BackgroundTasks,
    force: int = Query(default=0, ge=0, le=1),
) -> dict[str, Any]:
    _validate_sid(sid)

    if force != 1:
        try:
            cached_recipe = s3_io.get_json(s3_io.recipe_key(sid), cfg=settings)
        except (ValueError, ClientError, BotoCoreError) as exc:
            logger.warning("Could not read cached recipe for sid=%s: %s", sid, exc)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        if isinstance(cached_recipe, dict):
            job_store.init_job(sid, stage="done")
            job_store.add_trace(
                sid,
                "cache",
                f"Returned cached recipe from {s3_io.recipe_key(sid)}",
            )
            return {"status": "done", "cached": True, "recipe": cached_recipe}

    if not job_store.try_start_job(sid, stage="uploaded"):
        return {"status": "started"}

    try:
        video_exists = s3_io.exists(s3_io.video_key(sid), cfg=settings)
    except (ValueError, ClientError, BotoCoreError) as exc:
        job_store.fail_job(sid, f"Failed checking video in S3: {exc}")
        raise HTTPException(status_code=503, detail=f"Failed checking video in S3: {exc}") from exc

    if not video_exists:
        msg = f"Video not found at s3://{settings.s3_bucket}/{s3_io.video_key(sid)}"
        job_store.fail_job(sid, msg)
        raise HTTPException(status_code=404, detail=msg)

    background_tasks.add_task(_run_pipeline_bg, sid, force == 1)
    return {"status": "started"}


@app.get("/status/{sid}", response_model=JobStatusResponse)
def get_status(sid: str) -> dict[str, Any]:
    _validate_sid(sid)
    status = job_store.get_status(sid)
    if status is not None:
        return status

    try:
        if s3_io.exists(s3_io.recipe_key(sid), cfg=settings):
            return {
                "stage": "done",
                "error": None,
                "trace": [
                    {
                        "tool": "cache",
                        "summary": f"Recipe available at {s3_io.recipe_key(sid)}",
                        "timestamp": "",
                    }
                ],
            }

        if s3_io.exists(s3_io.video_key(sid), cfg=settings):
            return {"stage": "uploaded", "error": None, "trace": []}
    except (ValueError, ClientError, BotoCoreError) as exc:
        logger.warning("Could not query S3 status for sid=%s: %s", sid, exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    raise HTTPException(status_code=404, detail=f"Session '{sid}' not found.")


@app.get("/recipe/{sid}")
def get_recipe(sid: str) -> dict[str, Any]:
    _validate_sid(sid)
    try:
        recipe = s3_io.get_json(s3_io.recipe_key(sid), cfg=settings)
    except (ValueError, ClientError, BotoCoreError) as exc:
        logger.warning("Could not fetch recipe for sid=%s: %s", sid, exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if not isinstance(recipe, dict):
        raise HTTPException(status_code=404, detail=f"Recipe for '{sid}' is not ready.")
    return recipe


@app.get("/sessions")
def get_sessions() -> dict[str, Any]:
    if not settings.s3_bucket:
        return {"sessions": [], "warning": "S3_BUCKET is not configured."}
    try:
        items = s3_io.list_sessions(cfg=settings)
    except Exception as exc:
        logger.warning("Could not list S3 sessions: %s", exc)
        return {"sessions": [], "warning": str(exc)}

    for item in items:
        mem = job_store.get_status(item["sid"])
        if mem:
            item["stage"] = mem["stage"]
        else:
            item["stage"] = "done" if item.get("has_recipe") else "uploaded"
    return {"sessions": items}
