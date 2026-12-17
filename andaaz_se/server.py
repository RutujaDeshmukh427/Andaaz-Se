"""FastAPI web server for the Andaaz Se interactive hackathon demo."""

import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from andaaz_se.features.video_features import export_subclip_gif
from andaaz_se.pipeline import AndaazRecipePipeline

BASE_DIR = Path(__file__).resolve().parent.parent
CHECKPOINT_PATH = BASE_DIR / "checkpoints" / "andaaz_model.pt"
EVAL_REPORT_PATH = BASE_DIR / "checkpoints" / "eval_report.json"
BENCHMARK_VAL_DIR = BASE_DIR / "benchmark_data" / "val"
OUTPUTS_DIR = BASE_DIR / "outputs"
WEB_INDEX = Path(__file__).resolve().parent / "web" / "index.html"

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
if (BASE_DIR / "benchmark_data").exists():
    pass

app = FastAPI(title="Andaaz Se — Interactive Demo Server", version="1.0.0")
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")
if (BASE_DIR / "benchmark_data").exists():
    app.mount("/benchmark_data", StaticFiles(directory=str(BASE_DIR / "benchmark_data")), name="benchmark_data")

_PIPELINE_CACHE: Optional[AndaazRecipePipeline] = None


def _get_pipeline() -> AndaazRecipePipeline:
    global _PIPELINE_CACHE
    if _PIPELINE_CACHE is None:
        if not CHECKPOINT_PATH.exists():
            raise HTTPException(status_code=500, detail="Model checkpoint not found. Run `python3 -m andaaz_se.train`.")
        _PIPELINE_CACHE = AndaazRecipePipeline(checkpoint_path=str(CHECKPOINT_PATH))
    return _PIPELINE_CACHE


def _to_web_url(path_str: Optional[str]) -> Optional[str]:
    if not path_str:
        return None
    p = Path(path_str).resolve()
    try:
        rel = p.relative_to(BASE_DIR.resolve())
        return "/" + rel.as_posix()
    except ValueError:
        return path_str


def _decorate_recipe_urls(recipe: Dict[str, Any], full_gif_path: Optional[str] = None) -> Dict[str, Any]:
    data = json.loads(json.dumps(recipe))
    data["video_url"] = _to_web_url(data.get("video_path"))
    data["preview_gif_url"] = _to_web_url(full_gif_path) if full_gif_path else None
    for ing in data.get("ingredients", []):
        ing["evidence_clip_url"] = _to_web_url(ing.get("evidence_clip_path"))
        ing["evidence_gif_url"] = _to_web_url(ing.get("evidence_gif_path"))
    for st in data.get("steps", []):
        st["keyframe_url"] = _to_web_url(st.get("keyframe_path"))
        st["evidence_clip_url"] = _to_web_url(st.get("evidence_clip_path"))
        st["evidence_gif_url"] = _to_web_url(st.get("evidence_gif_path"))
    for cp in data.get("sensory_checkpoints", []):
        cp["keyframe_url"] = _to_web_url(cp.get("keyframe_path"))
    return data


def _list_val_episodes() -> List[Dict[str, str]]:
    if not BENCHMARK_VAL_DIR.exists():
        return []
    eps = []
    for mp4 in sorted(BENCHMARK_VAL_DIR.glob("ep_val_*.mp4")):
        ep_id = mp4.stem
        tx = BENCHMARK_VAL_DIR / f"{ep_id}_transcript.json"
        if tx.exists():
            eps.append({"episode_id": ep_id, "label": f"Dadi Kitchen Session · {ep_id}"})
    return eps


def _run_episode(episode_id: str) -> Dict[str, Any]:
    video_path = BENCHMARK_VAL_DIR / f"{episode_id}.mp4"
    transcript_path = BENCHMARK_VAL_DIR / f"{episode_id}_transcript.json"
    if not video_path.exists() or not transcript_path.exists():
        raise HTTPException(status_code=404, detail=f"Episode {episode_id} not found.")

    out_dir = OUTPUTS_DIR / f"web_{episode_id}"
    pipe = _get_pipeline()
    t0 = time.perf_counter()
    recipe = pipe.process_video(
        video_path=str(video_path),
        transcript_path=str(transcript_path),
        out_dir=str(out_dir),
        export_clips=True,
    )
    full_gif = out_dir / "assets" / "full_preview.gif"
    if not full_gif.exists():
        export_subclip_gif(str(video_path), 0.0, float(recipe["duration_s"]), str(full_gif), target_fps=4.0)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    decorated = _decorate_recipe_urls(recipe, str(full_gif))
    decorated["inference_ms"] = elapsed_ms
    decorated["episode_id"] = episode_id
    return decorated


class DemoRequest(BaseModel):
    episode_id: str = "ep_val_00"


@app.get("/", response_class=HTMLResponse)
def serve_home() -> FileResponse:
    return FileResponse(str(WEB_INDEX))


@app.get("/api/bootstrap")
def api_bootstrap() -> Dict[str, Any]:
    episodes = _list_val_episodes()
    eval_report = (
        json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
        if EVAL_REPORT_PATH.exists()
        else {}
    )
    default_ep = episodes[0]["episode_id"] if episodes else None
    initial_recipe = _run_episode(default_ep) if default_ep else None
    return {
        "episodes": episodes,
        "eval_report": eval_report,
        "recipe": initial_recipe,
    }


@app.post("/api/run-demo")
def api_run_demo(req: DemoRequest) -> Dict[str, Any]:
    return _run_episode(req.episode_id)


@app.post("/api/analyze")
async def api_analyze(
    video: UploadFile = File(...),
    transcript: Optional[UploadFile] = File(None),
) -> Dict[str, Any]:
    stamp = str(int(time.time() * 1000))
    up_dir = OUTPUTS_DIR / f"upload_{stamp}"
    up_dir.mkdir(parents=True, exist_ok=True)

    vid_ext = Path(video.filename or "clip.mp4").suffix or ".mp4"
    vid_path = up_dir / f"input{vid_ext}"
    with vid_path.open("wb") as fh:
        shutil.copyfileobj(video.file, fh)

    tx_path: Optional[Path] = None
    if transcript is not None and transcript.filename:
        tx_ext = Path(transcript.filename).suffix or ".json"
        tx_path = up_dir / f"transcript{tx_ext}"
        with tx_path.open("wb") as fh:
            shutil.copyfileobj(transcript.file, fh)

    pipe = _get_pipeline()
    t0 = time.perf_counter()
    try:
        recipe = pipe.process_video(
            video_path=str(vid_path),
            transcript_path=str(tx_path) if tx_path else None,
            out_dir=str(up_dir / "out"),
            export_clips=True,
        )
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid transcript or input: {exc}") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=f"Could not process video: {exc}") from exc

    full_gif = up_dir / "out" / "assets" / "full_preview.gif"
    full_gif_str: Optional[str] = None
    try:
        export_subclip_gif(
            str(vid_path),
            0.0,
            min(36.0, max(0.5, float(recipe["duration_s"]))),
            str(full_gif),
            target_fps=4.0,
        )
        full_gif_str = str(full_gif)
    except Exception:
        full_gif_str = None
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    decorated = _decorate_recipe_urls(recipe, full_gif_str)
    decorated["inference_ms"] = elapsed_ms
    decorated["episode_id"] = video.filename or "uploaded_clip"
    return decorated


def main() -> None:
    import uvicorn

    uvicorn.run("andaaz_se.server:app", host="127.0.0.1", port=8505, reload=False)


if __name__ == "__main__":
    main()
