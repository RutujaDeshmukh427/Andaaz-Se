"""Local video caching, ffmpeg window frame extraction, and sharpness filtering."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2

from backend import s3_io
from backend.config import Settings, settings


def video_duration(video_path: str | Path) -> float:
    """Return video duration in seconds using OpenCV metadata."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        if fps <= 0.0 or frame_count <= 0.0:
            return 0.0
        return round(float(frame_count / fps), 2)
    finally:
        cap.release()


def ensure_local_video(
    sid: str,
    cfg: Settings = settings,
    force: bool = False,
) -> tuple[Path, float]:
    """Download videos/{sid}/raw.mp4 to local cache (refreshing when force=True) and return (path, duration_s)."""
    safe_sid = s3_io.validate_sid(sid)
    local_path = cfg.video_cache_dir / safe_sid / "raw.mp4"
    if force or not local_path.exists() or local_path.stat().st_size == 0:
        s3_io.download_file(s3_io.video_key(safe_sid), local_path, cfg=cfg)
    duration_s = video_duration(local_path)
    return local_path, duration_s


def extract_window(
    video_path: str | Path,
    start: float,
    end: float,
    fps: int = 2,
    out_dir: str | Path | None = None,
    cfg: Settings = settings,
) -> list[tuple[float, str]]:
    """Extract frames in [max(0, start), end] via ffmpeg and return (timestamp_sec, path) pairs."""
    clamped_start = max(0.0, float(start))
    clamped_end = max(clamped_start + 0.5, float(end))

    if out_dir is None:
        base_tmp = cfg.video_cache_dir / "windows"
        base_tmp.mkdir(parents=True, exist_ok=True)
        target_dir = Path(tempfile.mkdtemp(prefix="win_", dir=str(base_tmp)))
    else:
        target_dir = Path(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

    output_pattern = str(target_dir / "f_%03d.jpg")
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-ss",
        f"{clamped_start:.3f}",
        "-to",
        f"{clamped_end:.3f}",
        "-i",
        str(video_path),
        "-vf",
        f"fps={fps},scale=768:-2",
        output_pattern,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {proc.stderr.strip()}")

    frame_paths = sorted(target_dir.glob("f_*.jpg"))
    return [
        (round(clamped_start + idx / fps, 2), str(frame_path))
        for idx, frame_path in enumerate(frame_paths)
    ]


def sharpness(path: str | Path) -> float:
    """Estimate frame sharpness via variance of the grayscale Laplacian."""
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return 0.0
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def pick_best(frames: list[tuple[float, str]], k: int = 4) -> list[tuple[float, str]]:
    """Keep the sharpest 2*k frames, then return k evenly spaced frames sorted by time."""
    if not frames or k <= 0:
        return []
    if len(frames) <= k:
        return sorted(frames, key=lambda item: item[0])

    scored = [(sharpness(path), ts, path) for ts, path in frames]
    sharp_pool = sorted(scored, key=lambda item: item[0], reverse=True)[: 2 * k]
    by_time = sorted(sharp_pool, key=lambda item: item[1])

    if len(by_time) <= k:
        return [(ts, path) for _, ts, path in by_time]

    if k == 1:
        mid = by_time[len(by_time) // 2]
        return [(mid[1], mid[2])]

    selected: list[tuple[float, str]] = []
    last_idx = -1
    max_idx = len(by_time) - 1
    for step in range(k):
        idx = round(step * max_idx / (k - 1))
        if idx <= last_idx:
            idx = min(max_idx, last_idx + 1)
        last_idx = idx
        _, ts, path = by_time[idx]
        selected.append((ts, path))
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description="Test frame extraction and sharpness picking.")
    parser.add_argument("--video", required=True, help="Local video path")
    parser.add_argument("--start", type=float, required=True, help="Window start seconds")
    parser.add_argument("--end", type=float, required=True, help="Window end seconds")
    parser.add_argument("--k", type=int, default=4, help="Number of sharp frames to keep")
    args = parser.parse_args()

    extracted = extract_window(args.video, args.start, args.end)
    best = pick_best(extracted, k=args.k)
    for ts, path in best:
        print(f"ts={ts:.2f}s sharpness={sharpness(path):.1f} path={path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
