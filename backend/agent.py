"""Strands Agent orchestration turning Hinglish transcript + video moments into recipe.json."""

import argparse
import logging
import sys
import threading
from typing import Any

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
_AGENT_RUN_LOCK = threading.Lock()

SYSTEM_PROMPT = """You turn a grandmother's Hinglish cooking commentary into a recipe a first-timer can follow.
Process:
1. Call get_transcript.
2. List every step. Mark moments that need eyes: vague quantities ("thoda sa","itna","bas"),
   gestures ("aise","ye"), and state cues ("jab rang badal jaye", before milk/khoya/sugar goes in).
3. Call inspect_moments ONCE with all requests batched. Ask specific questions
   (what does she hold? how much leaves it? what do the carrots look like right before X?).
4. If any result has confidence "low", make ONE follow-up inspect_moments call with a wider window or sharper question.
5. Never invent exact grams. Give ranges, confidence, and "add less, taste, adjust" for gesture quantities.
6. Fix obvious transcript mishearings using what the frames show (e.g. "koya" -> "khoya").
7. Every step must contain: action, dadi_quote + timestamp, quantity range + confidence,
   dont_move_on_until (visual cue), reference_frame, what_can_go_wrong.
8. Call save_recipe with the final JSON.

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


def build_agent(cfg: Settings = settings) -> Agent:
    """Create a Strands Agent backed by Amazon Bedrock Converse."""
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
    return Agent(
        model=model,
        tools=[tools.get_transcript, tools.inspect_moments, tools.save_recipe],
        system_prompt=SYSTEM_PROMPT,
    )


def run_pipeline(sid: str, force: bool = False, cfg: Settings = settings) -> dict[str, Any]:
    """Run the full S3 -> Transcribe -> Strands + Vision -> Recipe S3 pipeline."""
    recipe_s3_key = s3_io.recipe_key(sid)
    if not force:
        cached = s3_io.get_json(recipe_s3_key, cfg=cfg)
        if isinstance(cached, dict):
            job_store.init_job(sid, stage="done")
            job_store.add_trace(sid, "cache", f"Returned cached recipe from {recipe_s3_key}")
            return cached

    job_store.init_job(sid, stage="uploaded")
    try:
        job_store.set_stage(sid, "transcribing")
        segments = transcribe_job.transcribe_session(sid, force=force, cfg=cfg)
        job_store.add_trace(
            sid,
            "transcribe_job",
            f"Prepared {len(segments)} utterance segments",
        )

        video_path, duration_s = frames_mod.ensure_local_video(sid, cfg=cfg)
        job_store.set_stage(sid, "analyzing")
        with _AGENT_RUN_LOCK:
            tools.set_session_context(
                sid=sid,
                video_path=video_path,
                duration_s=duration_s,
                segments=segments,
            )

            try:
                agent = build_agent(cfg=cfg)
                user_prompt = (
                    f"Process cooking video session '{sid}' (duration {duration_s:.1f}s). "
                    "Follow your process step by step and call save_recipe when done."
                )
                agent(user_prompt)
            finally:
                tools.clear_session_context()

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
