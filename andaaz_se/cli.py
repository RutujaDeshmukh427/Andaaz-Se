"""Command-line interface for running Andaaz Se recipe extraction."""

import argparse
import json
from pathlib import Path

from andaaz_se.pipeline import AndaazRecipePipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Andaaz Se: Extract a calibrated recipe from a cooking video.")
    parser.add_argument("--video", help="Path to cooking video (.mp4/.mov)")
    parser.add_argument("--transcript", help="Path to transcript (.json or .srt). Uses Whisper if omitted.")
    parser.add_argument("--checkpoint", default="checkpoints/andaaz_model.pt")
    parser.add_argument("--out-dir", default="outputs/latest_recipe")
    parser.add_argument("--demo", action="store_true", help="Run on held-out validation video ep_val_00.")
    args = parser.parse_args()

    video_path = args.video
    transcript_path = args.transcript
    if args.demo:
        video_path = "benchmark_data/val/ep_val_00.mp4"
        transcript_path = "benchmark_data/val/ep_val_00_transcript.json"

    if not video_path:
        parser.error("Provide --video <path> or --demo")

    pipeline = AndaazRecipePipeline(checkpoint_path=args.checkpoint)
    recipe = pipeline.process_video(
        video_path=video_path,
        transcript_path=transcript_path,
        out_dir=args.out_dir,
        export_clips=True,
    )
    print(f"Generated recipe -> {Path(args.out_dir) / 'recipe.md'}")
    print(json.dumps({"ingredients": recipe["ingredients"], "checkpoints": recipe["sensory_checkpoints"]}, indent=2))


if __name__ == "__main__":
    main()
