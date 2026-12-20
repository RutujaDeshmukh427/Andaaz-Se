"""Strands Agent orchestration turning Hinglish transcript + video moments into recipe.json."""

import argparse
import logging
import sys
from typing import Any, Optional

from botocore.config import Config
from strands import Agent
from strands.models import BedrockModel

from backend import frames as frames_mod
from backend import s3_io
from backend import tools
from backend import transcribe_job
from backend.config import Settings, settings
from backend.jobs import job_store

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You turn a grandmother's Hinglish cooking commentary into a recipe a first-timer can follow.
Process:
1. Call get_transcript.
2. List every step. Mark moments that need eyes: vague quantities ("thoda sa","itna","bas"),
   gestures ("aise","ye"), and state cues ("jab rang badal jaye", before adding liquid/spices/aromatics).
3. Call inspect_moments ONCE with all requests batched as a JSON list, e.g.:
   [{"segment_id": 3, "cue_type": "quantity", "question": "What tool does she hold and how much is added?"},
    {"segment_id": 6, "cue_type": "state_before_action", "question": "What do the contents look like right before liquid goes in?"}]
   - segment_id MUST be the integer [id] from get_transcript (e.g. 1, 2, 3), NEVER the session ID.
   - cue_type MUST be one of: "quantity", "state_before_action", "state_to_reach".
4. If any result has confidence "low", make ONE follow-up inspect_moments call with a sharper question.
5. Never invent exact grams. Give ranges, confidence, and "add less, taste, adjust" for gesture quantities.
6. Fix obvious transcript mishearings using what the frames show (e.g. "koya" -> "khoya").
7. Every step must contain: action, dadi_quote + timestamp, quantity range + confidence,
   dont_move_on_until (visual cue), reference_frame (must be an exact key returned by inspect_moments), what_can_go_wrong.
8. You MUST call the save_recipe tool with the final JSON string (do NOT just print JSON in text). If a step has no measurable quantity, set "quantity": null. Always quote low/high as strings (e.g. "1.5", "2").

Output schema requirements for save_recipe:
{
  "dish": "string",
  "prep_equipment": ["string"],
  "total_active_time": "string (optional)",
  "steps": [
    {
      "n": 1,
      "action": "string",
      "dadi_quote": "string",
      "timestamp": 12.5,
      "quantity": {
        "low": "1.5",
        "high": "2",
        "unit": "tbsp",
        "confidence": "low|medium|high",
        "basis": "serving spoon, about 2/3 full"
      },
      "dont_move_on_until": "visual state cue from the pan frames",
      "reference_frame": "frames/{sid}/{mm_ss}.jpg returned by inspect_moments",
      "what_can_go_wrong": "beginner pitfall and recovery",
      "taste_check": "optional check"
    }
  ]
}
"""


def build_agent(
    cfg: Settings = settings,
    tool_list: Optional[list[Any]] = None,
) -> Agent:
    """Create a Strands Agent backed by Bedrock Mantle (OpenAI-compatible) or Bedrock Runtime."""
    if cfg.bedrock_provider == "mantle":
        try:
            from strands.models.openai import OpenAIModel
        except ImportError as exc:
            raise RuntimeError(
                "BEDROCK_PROVIDER=mantle requires openai. Install backend/requirements.txt."
            ) from exc
        model = OpenAIModel(
            client_args={
                "api_key": cfg.require_bedrock_api_key(),
                "base_url": cfg.bedrock_mantle_base_url,
                "max_retries": 4,
                "timeout": 120.0,
            },
            model_id=cfg.agent_model_id,
            params={
                "max_tokens": 4096,
                "temperature": 0.2,
            },
        )
    else:
        model = BedrockModel(
            model_id=cfg.agent_model_id,
            region_name=cfg.bedrock_region,
            max_tokens=4096,
            temperature=0.2,
            boto_client_config=Config(
                retries={"max_attempts": 5, "mode": "adaptive"},
                connect_timeout=5,
                read_timeout=120,
            ),
        )
    active_tools = (
        tool_list
        if tool_list is not None
        else [tools.get_transcript, tools.inspect_moments, tools.save_recipe]
    )
    return Agent(
        model=model,
        tools=active_tools,
        system_prompt=SYSTEM_PROMPT,
    )


def run_pipeline(
    sid: str,
    force: bool = False,
    cfg: Settings = settings,
    job_already_started: bool = False,
) -> dict[str, Any]:
    """Run the full S3 -> Faster-Whisper -> FFmpeg/OpenCV -> Nova Pro -> Strands Agent -> S3 pipeline."""
    s3_io.validate_sid(sid)
    recipe_s3_key = s3_io.recipe_key(sid)
    if not force:
        cached = s3_io.get_json(recipe_s3_key, cfg=cfg)
        if isinstance(cached, dict):
            job_store.init_job(sid, stage="done")
            job_store.add_trace(sid, "cache", f"Returned cached recipe from {recipe_s3_key}")
            return cached

    if not job_already_started:
        if not job_store.try_start_job(sid, stage="uploaded"):
            raise RuntimeError(f"Pipeline for session '{sid}' is already running.")

    try:
        # Download once up front so transcription (local Faster-Whisper) and FFmpeg share the file.
        video_path, duration_s = frames_mod.ensure_local_video(sid, cfg=cfg, force=force)

        job_store.set_stage(sid, "transcribing")
        segments = transcribe_job.transcribe_session(
            sid,
            force=force,
            cfg=cfg,
            local_video_path=video_path,
        )
        engine = (
            f"Faster-Whisper ({cfg.whisper_model})"
            if cfg.transcribe_provider == "local"
            else "Amazon Transcribe / fallback"
        )
        job_store.add_trace(
            sid,
            "transcribe_job",
            f"Prepared {len(segments)} utterance segments via {engine}",
        )

        job_store.set_stage(sid, "analyzing")
        logger.info(
            "Running Strands agent for sid=%s (provider=%s, vision=%s, agent=%s)",
            sid,
            cfg.bedrock_provider,
            cfg.vision_model_id,
            cfg.agent_model_id,
        )
        ctx = tools.SessionContext(
            sid=sid,
            video_path=str(video_path),
            duration_s=duration_s,
            segments=list(segments),
            cfg=cfg,
        )
        agent = build_agent(cfg=cfg, tool_list=tools.create_tools(ctx))
        user_prompt = (
            f"Process cooking video session '{sid}' (duration {duration_s:.1f}s). "
            "Follow your process step by step and call save_recipe when done."
        )
        agent(user_prompt)

        recipe = s3_io.get_json(recipe_s3_key, cfg=cfg)
        if not isinstance(recipe, dict):
            logger.info("Agent did not invoke save_recipe yet for sid=%s; prompting once more", sid)
            agent(
                "You printed the recipe without calling save_recipe. "
                "Call the save_recipe tool NOW with your complete validated recipe JSON string. "
                "Ensure every reference_frame matches a key returned by inspect_moments."
            )
            recipe = s3_io.get_json(recipe_s3_key, cfg=cfg)

        if not isinstance(recipe, dict):
            raise RuntimeError("Agent finished without saving a valid recipe.json to S3.")

        job_store.set_stage(sid, "done")
        return recipe
    except Exception as exc:
        logger.exception("Pipeline failed for sid=%s", sid)
        job_store.fail_job(sid, str(exc))
        raise


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Run the Strands recipe extraction agent.")
    parser.add_argument("--sid", required=True, help="Session ID in S3 (videos/{sid}/raw.mp4)")
    parser.add_argument("--force", action="store_true", help="Re-run even if recipe.json is cached")
    args = parser.parse_args()

    try:
        recipe = run_pipeline(args.sid, force=args.force)
        print(f"Saved recipe for '{recipe.get('dish')}' with {len(recipe.get('steps', []))} steps.")
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
