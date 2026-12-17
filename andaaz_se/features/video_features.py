"""Spatiotemporal video feature extraction for cooking state, motion, and pour cues."""

from dataclasses import dataclass
from PIL import Image

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class VideoTimeline:
    """Sampled video frames and aligned 24-D feature matrix."""

    fps: float
    source_fps: float
    duration_s: float
    timestamps: np.ndarray  # shape: [T]
    features: np.ndarray  # shape: [T, 24]
    motion_scores: np.ndarray  # shape: [T]
    pan_diff_scores: np.ndarray  # shape: [T]
    frame_size: Tuple[int, int]  # (width, height)


def _compute_frame_features(
    frame_bgr: np.ndarray,
    prev_gray: Optional[np.ndarray],
    anchor_bgr: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Compute a 24-D physically grounded feature vector for a single cooking frame."""
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    # Pan ROI (central 56% of frame) vs Rim/Entry ROI (outer ring)
    y1, y2 = int(h * 0.22), int(h * 0.78)
    x1, x2 = int(w * 0.22), int(w * 0.78)
    pan_bgr = frame_bgr[y1:y2, x1:x2]
    pan_hsv = hsv[y1:y2, x1:x2]
    pan_gray = gray[y1:y2, x1:x2]

    rim_mask = np.ones((h, w), dtype=bool)
    rim_mask[y1:y2, x1:x2] = False

    # 1-6: Pan BGR & HSV normalized means
    pan_bgr_mean = pan_bgr.mean(axis=(0, 1)) / 255.0  # [B, G, R]
    pan_h_mean = pan_hsv[:, :, 0].mean() / 180.0
    pan_s_mean = pan_hsv[:, :, 1].mean() / 255.0
    pan_v_mean = pan_hsv[:, :, 2].mean() / 255.0

    # 7-9: Pan color ratios: orange/carrot mask, white/milk mask, dark/caramelized mask
    hue = pan_hsv[:, :, 0]
    sat = pan_hsv[:, :, 1]
    val = pan_hsv[:, :, 2]
    carrot_ratio = float(np.mean((hue <= 22) & (sat >= 90) & (val >= 70)))
    milk_white_ratio = float(np.mean((sat <= 55) & (val >= 175)))
    gloss_specular_ratio = float(np.mean((val >= 210) & (sat <= 120)))

    # 10-11: Texture granularity (Laplacian variance) & moisture/wetness edge softness
    lap = cv2.Laplacian(pan_gray, cv2.CV_32F)
    texture_energy = float(min(np.var(lap) / 1500.0, 2.0))
    grad_x = cv2.Sobel(pan_gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(pan_gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = float(min(np.mean(np.hypot(grad_x, grad_y)) / 80.0, 2.0))

    # 12-15: Skin/hand & metallic utensil entry cues in rim and pan
    skin_mask = ((hsv[:, :, 0] >= 3) & (hsv[:, :, 0] <= 24) & (hsv[:, :, 1] >= 45) & (hsv[:, :, 1] <= 175) & (hsv[:, :, 2] >= 90))
    hand_rim_ratio = float(np.mean(skin_mask[rim_mask]))
    hand_pan_ratio = float(np.mean(skin_mask[y1:y2, x1:x2]))
    metal_mask = (hsv[:, :, 1] <= 42) & (hsv[:, :, 2] >= 120) & (hsv[:, :, 2] <= 215)
    utensil_pan_ratio = float(np.mean(metal_mask[y1:y2, x1:x2]))
    pan_saturation_std = float(np.std(sat) / 128.0)

    # 16-20: Temporal motion (pan vs rim) and cumulative pre/post pan delta
    if prev_gray is not None:
        diff = cv2.absdiff(gray, prev_gray).astype(np.float32) / 255.0
        pan_motion = float(np.mean(diff[y1:y2, x1:x2]))
        rim_motion = float(np.mean(diff[rim_mask]))
        peak_motion = float(np.percentile(diff[y1:y2, x1:x2], 95))
        active_motion_area = float(np.mean(diff[y1:y2, x1:x2] > 0.08))
    else:
        pan_motion = 0.0
        rim_motion = 0.0
        peak_motion = 0.0
        active_motion_area = 0.0

    if anchor_bgr is not None:
        anchor_pan = anchor_bgr[y1:y2, x1:x2].astype(np.float32) / 255.0
        curr_pan = pan_bgr.astype(np.float32) / 255.0
        pan_state_delta = float(np.mean(np.abs(curr_pan - anchor_pan)))
        brightness_delta = float(np.mean(curr_pan) - np.mean(anchor_pan))
        redness_delta = float(np.mean(curr_pan[:, :, 2]) - np.mean(anchor_pan[:, :, 2]))
    else:
        pan_state_delta = 0.0
        brightness_delta = 0.0
        redness_delta = 0.0

    # 21-24: Steam/haze proxy (low contrast + high brightness) & global motion score
    pan_contrast = float(np.std(pan_gray) / 128.0)
    steam_haze = float(max(0.0, pan_v_mean - pan_contrast * 0.8))

    vec = np.array(
        [
            pan_bgr_mean[0],
            pan_bgr_mean[1],
            pan_bgr_mean[2],
            pan_h_mean,
            pan_s_mean,
            pan_v_mean,
            carrot_ratio,
            milk_white_ratio,
            gloss_specular_ratio,
            texture_energy,
            edge_mag,
            hand_rim_ratio,
            hand_pan_ratio,
            utensil_pan_ratio,
            pan_saturation_std,
            pan_motion * 5.0,
            rim_motion * 5.0,
            peak_motion * 2.5,
            active_motion_area * 3.0,
            pan_state_delta * 4.0,
            brightness_delta * 4.0,
            redness_delta * 4.0,
            pan_contrast,
            steam_haze,
        ],
        dtype=np.float32,
    )

    combined_motion = float(0.6 * (pan_motion * 5.0) + 0.4 * (rim_motion * 5.0) + 0.5 * active_motion_area)
    return vec, gray, combined_motion, pan_state_delta * 4.0


def extract_video_timeline(
    video_path: str,
    sample_fps: float = 2.0,
    resize_width: int = 256,
) -> VideoTimeline:
    """Decode a video file at sample_fps and compute a 24-D feature timeline."""
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 320)
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 240)
    duration_s = total_frames / source_fps if total_frames > 0 else 0.0

    step = max(1, int(round(source_fps / sample_fps)))
    anchor_lag = max(1, int(round(1.5 * sample_fps)))

    features_list: List[np.ndarray] = []
    timestamps_list: List[float] = []
    motion_list: List[float] = []
    diff_list: List[float] = []
    recent_bgr: List[np.ndarray] = []
    prev_gray: Optional[np.ndarray] = None

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % step == 0:
            scale = resize_width / float(frame.shape[1])
            resized_h = max(64, int(round(frame.shape[0] * scale)))
            small = cv2.resize(frame, (resize_width, resized_h), interpolation=cv2.INTER_AREA)

            anchor = recent_bgr[-anchor_lag] if len(recent_bgr) >= anchor_lag else (recent_bgr[0] if recent_bgr else None)
            vec, prev_gray, motion_score, pan_delta = _compute_frame_features(small, prev_gray, anchor)

            t_sec = frame_idx / source_fps
            features_list.append(vec)
            timestamps_list.append(t_sec)
            motion_list.append(motion_score)
            diff_list.append(pan_delta)
            recent_bgr.append(small)
            if len(recent_bgr) > anchor_lag * 3:
                recent_bgr.pop(0)
        frame_idx += 1

    cap.release()

    if not features_list:
        raise RuntimeError(f"Decoded 0 frames from video: {video_path}")

    return VideoTimeline(
        fps=sample_fps,
        source_fps=float(source_fps),
        duration_s=float(duration_s or timestamps_list[-1]),
        timestamps=np.array(timestamps_list, dtype=np.float32),
        features=np.stack(features_list, axis=0),
        motion_scores=np.array(motion_list, dtype=np.float32),
        pan_diff_scores=np.array(diff_list, dtype=np.float32),
        frame_size=(orig_w, orig_h),
    )


def slice_temporal_window(
    timeline: VideoTimeline,
    center_s: float,
    half_window_s: float = 4.5,
    num_slots: int = 19,
) -> Tuple[np.ndarray, np.ndarray]:
    """Slice a fixed-length temporal feature window around center_s with edge padding."""
    offsets = np.linspace(-half_window_s, half_window_s, num_slots, dtype=np.float32)
    target_times = center_s + offsets
    indices = np.searchsorted(timeline.timestamps, target_times, side="left")
    indices = np.clip(indices, 0, len(timeline.timestamps) - 1)

    # Check nearest neighbor between idx and idx-1
    prev_indices = np.clip(indices - 1, 0, len(timeline.timestamps) - 1)
    choose_prev = np.abs(timeline.timestamps[prev_indices] - target_times) < np.abs(
        timeline.timestamps[indices] - target_times
    )
    nearest = np.where(choose_prev, prev_indices, indices)
    window_feats = timeline.features[nearest]  # [num_slots, 24]
    return window_feats, timeline.timestamps[nearest]


def detect_silent_motion_peaks(
    timeline: VideoTimeline,
    occupied_intervals: List[Tuple[float, float]],
    threshold: float = 0.22,
    min_gap_s: float = 3.0,
) -> List[Tuple[float, float, float]]:
    """Find visual action spikes not covered by any spoken cue interval."""
    peaks: List[Tuple[float, float, float]] = []
    combined = 0.7 * timeline.motion_scores + 0.3 * timeline.pan_diff_scores
    n = len(combined)
    if n < 3:
        return peaks

    last_peak_t = -999.0
    for i in range(1, n - 1):
        score = float(combined[i])
        t = float(timeline.timestamps[i])
        if score < threshold:
            continue
        if score < combined[i - 1] or score < combined[i + 1]:
            continue
        if any(s - 1.5 <= t <= e + 1.5 for s, e in occupied_intervals):
            continue
        if t - last_peak_t < min_gap_s:
            continue
        peaks.append((max(0.0, t - 1.0), min(timeline.duration_s, t + 1.5), score))
        last_peak_t = t

    return peaks


def extract_keyframe_image(video_path: str, timestamp_s: float, out_path: str) -> str:
    """Save a single frame from video_path at timestamp_s (with VFR/EOF fallback)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for keyframe: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frame_no = max(0, int(round(timestamp_s * fps)))
    if total_frames > 0:
        frame_no = min(frame_no, total_frames - 1)

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
    ret, frame = cap.read()
    if not ret:
        # Fallback for VFR/WebM containers where direct frame seek can fail
        cap.release()
        cap = cv2.VideoCapture(video_path)
        last_good = None
        idx = 0
        while idx <= frame_no:
            ok, f = cap.read()
            if not ok:
                break
            last_good = f
            idx += 1
        frame = last_good
        ret = frame is not None
    cap.release()
    if not ret or frame is None:
        raise RuntimeError(f"Failed to read frame at {timestamp_s:.2f}s")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), frame)
    return str(out)


def export_subclip_mp4(
    video_path: str,
    start_s: float,
    end_s: float,
    out_path: str,
) -> str:
    """Export an MP4 subclip [start_s, end_s] as visual evidence for vague measurements."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for subclip: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 320)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 240)
    start_frame = max(0, int(round(start_s * fps)))
    end_frame = max(start_frame + 1, int(round(end_s * fps)))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, fps, (w, h))

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    cur = start_frame
    while cur <= end_frame:
        ret, frame = cap.read()
        if not ret:
            break
        writer.write(frame)
        cur += 1

    writer.release()
    cap.release()
    return str(out)


def export_subclip_gif(
    video_path: str,
    start_s: float,
    end_s: float,
    out_path: str,
    target_fps: float = 6.0,
    max_width: int = 480,
) -> str:
    """Export a browser-friendly looping animated GIF for [start_s, end_s]."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for GIF: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(round(fps / target_fps)))
    start_frame = max(0, int(round(start_s * fps)))
    end_frame = max(start_frame + 1, int(round(end_s * fps)))
    if total_frames > 0:
        start_frame = min(start_frame, max(0, total_frames - 1))
        end_frame = min(end_frame, total_frames - 1)

    def _resize_rgb(bgr: np.ndarray) -> Image.Image:
        h, w = bgr.shape[:2]
        if w > max_width:
            new_h = max(64, int(round(h * (max_width / float(w)))))
            bgr = cv2.resize(bgr, (max_width, new_h), interpolation=cv2.INTER_AREA)
        return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    frames_rgb: List[Image.Image] = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    cur = start_frame
    while cur <= end_frame:
        ret, frame = cap.read()
        if not ret:
            break
        if (cur - start_frame) % step == 0:
            frames_rgb.append(_resize_rgb(frame))
        cur += 1
    cap.release()

    if not frames_rgb:
        # Fallback for VFR/WebM containers where seek misses: decode sequentially from 0
        cap = cv2.VideoCapture(video_path)
        cur = 0
        while cur <= end_frame:
            ret, frame = cap.read()
            if not ret:
                break
            if cur >= start_frame and (cur - start_frame) % step == 0:
                frames_rgb.append(_resize_rgb(frame))
            elif cur < start_frame and not frames_rgb and cur % step == 0:
                last_seen = _resize_rgb(frame)
            cur += 1
        cap.release()
        if not frames_rgb and "last_seen" in locals():
            frames_rgb.append(last_seen)

    if not frames_rgb:
        raise RuntimeError(f"No frames decoded for GIF {video_path} [{start_s}, {end_s}]")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = int(round(1000.0 / target_fps))
    frames_rgb[0].save(
        str(out),
        save_all=True,
        append_images=frames_rgb[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return str(out)
