"""Amazon Bedrock multimodal vision calls (Mantle OpenAI-compatible or runtime Converse)."""

import argparse
import base64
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

_PROMPT_TEMPLATE = """You are watching a home cook (Dadi) prepare a dish.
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


@lru_cache(maxsize=4)
def get_mantle_client(base_url: str, api_key: str):
    """Return a cached, thread-safe OpenAI SDK client pointed at Amazon Bedrock Mantle."""
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "BEDROCK_PROVIDER=mantle requires the openai package. Install backend/requirements.txt."
        ) from exc
    return OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=60.0,
        max_retries=4,
    )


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


def _build_prompt(dadi_text: str, question: str, timestamps: list[float]) -> str:
    return _PROMPT_TEMPLATE.format(
        text=dadi_text.replace('"', '\\"'),
        question=question,
        ts=", ".join(f"{t:.2f}" for t in timestamps),
    )


def _ask_mantle(
    frames: list[tuple[float, str]],
    dadi_text: str,
    question: str,
    cfg: Settings,
) -> dict[str, Any]:
    content: list[dict[str, Any]] = []
    timestamps: list[float] = []

    for ts, frame_path in frames:
        b64 = base64.b64encode(Path(frame_path).read_bytes()).decode("ascii")
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            }
        )
        timestamps.append(round(float(ts), 2))

    content.append({"type": "text", "text": _build_prompt(dadi_text, question, timestamps)})

    client = get_mantle_client(cfg.bedrock_mantle_base_url, cfg.require_bedrock_api_key())
    response = client.chat.completions.create(
        model=cfg.vision_model_id,
        messages=[{"role": "user", "content": content}],
        temperature=0.1,
        max_tokens=600,
    )
    msg_content = response.choices[0].message.content if response.choices else ""
    if isinstance(msg_content, list):
        text = "\n".join(
            part.get("text", "") for part in msg_content if isinstance(part, dict)
        )
    else:
        text = msg_content or ""
    return parse_vision_json(text)


def _ask_runtime(
    frames: list[tuple[float, str]],
    dadi_text: str,
    question: str,
    cfg: Settings,
) -> dict[str, Any]:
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

    content_blocks.append({"text": _build_prompt(dadi_text, question, timestamps)})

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


def ask(
    frames: list[tuple[float, str]],
    dadi_text: str,
    question: str,
    cfg: Settings = settings,
) -> dict[str, Any]:
    """Inspect a short sequence of frames with Bedrock (Mantle or runtime) and return JSON."""
    if not frames:
        return {"confidence": "low", "why_uncertain": "no frames extracted"}
    if cfg.bedrock_provider == "mantle":
        return _ask_mantle(frames, dadi_text, question, cfg)
    return _ask_runtime(frames, dadi_text, question, cfg)


def main() -> int:
    parser = argparse.ArgumentParser(description="Test vision.ask on a video window.")
    parser.add_argument("--video", required=True, help="Local video path")
    parser.add_argument("--start", type=float, required=True, help="Window start seconds")
    parser.add_argument("--end", type=float, required=True, help="Window end seconds")
    parser.add_argument("--text", default="thoda sa ghee daal do", help="Dadi transcript text")
    parser.add_argument(
        "--question",
        default="What tool does she hold, how much is added, and how do the pan contents look?",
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
