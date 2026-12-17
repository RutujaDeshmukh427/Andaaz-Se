"""Amazon Bedrock Converse multimodal vision calls and tolerant JSON parsing."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import re
import sys
from typing import Any

import boto3
from botocore.config import Config

from backend.config import Settings, settings
from backend import frames as frames_mod

_BOTO_CONFIG = Config(
    retries={"max_attempts": 5, "mode": "adaptive"},
    connect_timeout=5,
    read_timeout=60,
    max_pool_connections=50,
)

_PROMPT_TEMPLATE = """You are watching a home cook (Dadi) make gajar ka halwa.
Her words at this moment: "{text}"
Question: {question}
Frames are in time order (timestamps in seconds: {ts}).
Return ONLY JSON:
{{"observation": "...",
 "gesture_or_tool": "what she holds/uses (spoon size, hand pinch, katori) or null",
 "quantity_estimate": {{"low":"...","high":"...","unit":"..."}} or null,
 "visual_state": "color, texture, volume, moisture, steam" or null,
 "best_frame_ts": 0.0,
 "confidence": "low|medium|high",
 "why_uncertain": "..." or null}}"""


@lru_cache(maxsize=4)
def get_bedrock_client(region_name: str):
    """Return a cached, thread-safe boto3 bedrock-runtime client."""
    return boto3.client("bedrock-runtime", region_name=region_name, config=_BOTO_CONFIG)


def parse_vision_json(raw_text: str) -> dict[str, Any]:
    """Tolerantly parse model JSON output, returning a low-confidence fallback on failure."""
    fallback = {"confidence": "low", "why_uncertain": "parse error"}
    if not raw_text or not raw_text.strip():
        return fallback

    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        return fallback

    candidate = match.group(0)
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        first_brace = cleaned.find("{")
        if first_brace == -1:
            return fallback
        try:
            parsed, _ = json.JSONDecoder().raw_decode(cleaned[first_brace:])
        except json.JSONDecodeError:
            return fallback

    if not isinstance(parsed, dict):
        return fallback
    return parsed


def ask(
    frames: list[tuple[float, str]],
    dadi_text: str,
    question: str,
    cfg: Settings = settings,
) -> dict[str, Any]:
    """Inspect a short sequence of frames with Bedrock Converse and return structured JSON."""
    if not frames:
        return {"confidence": "low", "why_uncertain": "no frames extracted"}

    content_blocks: list[dict[str, Any]] = []
    timestamps: list[float] = []

    for ts, frame_path in frames:
        img_bytes = Path(frame_path).read_bytes()
        content_blocks.append(
            {
                "image": {
                    "format": "jpeg",
                    "source": {"bytes": img_bytes},
                }
            }
        )
        timestamps.append(round(float(ts), 2))

    prompt = _PROMPT_TEMPLATE.format(
        text=dadi_text.replace('"', '\\"'),
        question=question,
        ts=", ".join(f"{t:.2f}" for t in timestamps),
    )
    content_blocks.append({"text": prompt})

    client = get_bedrock_client(cfg.bedrock_region)
    response = client.converse(
        modelId=cfg.vision_model_id,
        messages=[{"role": "user", "content": content_blocks}],
        inferenceConfig={
            "temperature": 0.1,
            "maxTokens": 600,
        },
    )

    msg_blocks = response.get("output", {}).get("message", {}).get("content", [])
    text_parts = [block["text"] for block in msg_blocks if "text" in block]
    return parse_vision_json("\n".join(text_parts))


def main() -> int:
    parser = argparse.ArgumentParser(description="Test vision.ask on a video window.")
    parser.add_argument("--video", required=True, help="Local video path")
    parser.add_argument("--start", type=float, required=True, help="Window start seconds")
    parser.add_argument("--end", type=float, required=True, help="Window end seconds")
    parser.add_argument("--text", default="thoda sa ghee daal do", help="Dadi transcript text")
    parser.add_argument(
        "--question",
        default="What tool does she hold, how much is added, and how do the carrots look?",
        help="Inspection question",
    )
    args = parser.parse_args()

    extracted = frames_mod.extract_window(args.video, args.start, args.end)
    best = frames_mod.pick_best(extracted, k=4)
    result = ask(best, args.text, args.question)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
