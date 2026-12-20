"""Physically grounded synthetic MP4 cooking benchmark generator for training & evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from andaaz_se.config import ACTION_TYPES, COOKING_STATES, QUANTITY_BUCKETS


@dataclass
class ScheduledEvent:
    action_type: str
    ingredient: str
    quantity_bucket: int  # -1 if none
    volume_ml: float
    action_start_s: float
    action_end_s: float
    speech_text: str
    speech_start_s: float
    speech_end_s: float
    is_live: bool
    is_silent: bool = False


_STATE_PALETTES: Dict[str, Dict[str, Any]] = {
    "raw_prep": {"bgr": (32, 118, 232), "radius": 0.34, "gloss": 4, "milk": 0.0, "steam": 0.04},
    "moisture_release": {"bgr": (28, 95, 205), "radius": 0.31, "gloss": 10, "milk": 0.0, "steam": 0.14},
    "ready_for_milk_glossy": {"bgr": (22, 84, 198), "radius": 0.25, "gloss": 34, "milk": 0.0, "steam": 0.07},
    "milk_simmering": {"bgr": (155, 195, 236), "radius": 0.35, "gloss": 22, "milk": 0.65, "steam": 0.16},
    "thickening_khoya": {"bgr": (75, 140, 224), "radius": 0.30, "gloss": 28, "milk": 0.28, "steam": 0.10},
    "ghee_separation_done": {"bgr": (20, 74, 185), "radius": 0.24, "gloss": 44, "milk": 0.05, "steam": 0.04},
}


def _make_utterance_with_words(start_s: float, end_s: float, text: str) -> Dict[str, Any]:
    tokens = text.split()
    dur = max(0.3, end_s - start_s)
    step = dur / max(1, len(tokens))
    words = [
        {"word": tok, "start_s": round(start_s + i * step, 3), "end_s": round(start_s + (i + 1) * step, 3)}
        for i, tok in enumerate(tokens)
    ]
    return {"start_s": round(start_s, 3), "end_s": round(end_s, 3), "text": text, "words": words}


_STAGE_DIR = Path(__file__).resolve().parent.parent / "assets" / "kitchen_stages"
_STAGE_IMG_CACHE: Dict[Tuple[str, int, int], np.ndarray] = {}


def _load_stage_image(stage_key: str, w: int, h: int) -> np.ndarray | None:
    """Load and cache a photorealistic kitchen stage image with extra margin for camera motion."""
    cache_key = (stage_key, w, h)
    if cache_key in _STAGE_IMG_CACHE:
        return _STAGE_IMG_CACHE[cache_key]
    img_path = _STAGE_DIR / f"{stage_key}.jpg"
    if not img_path.exists():
        return None
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    resized = cv2.resize(img, (w + 24, h + 24), interpolation=cv2.INTER_AREA)
    _STAGE_IMG_CACHE[cache_key] = resized
    return resized


def _draw_photorealistic_frame(
    rng: np.random.Generator,
    w: int,
    h: int,
    state_name: str,
    active_event: ScheduledEvent | None,
    t_sec: float,
    lighting_shift: float,
    jitter_xy: Tuple[int, int],
) -> np.ndarray | None:
    """Compose a realistic overhead kitchen frame from real stage photography + camera/steam motion."""
    blend_map = {
        "raw_prep": [("raw_prep", 1.0)],
        "moisture_release": [("raw_prep", 0.55), ("ready_for_milk_glossy", 0.45)],
        "ready_for_milk_glossy": [("ready_for_milk_glossy", 1.0)],
        "milk_simmering": [("milk_simmering", 1.0)],
        "thickening_khoya": [("milk_simmering", 0.40), ("ghee_separation_done", 0.60)],
        "ghee_separation_done": [("ghee_separation_done", 1.0)],
    }
    layers = blend_map.get(state_name, [("raw_prep", 1.0)])
    acc: np.ndarray | None = None
    for key, weight in layers:
        img = _load_stage_image(key, w, h)
        if img is None:
            return None
        acc = img.astype(np.float32) * weight if acc is None else acc + img.astype(np.float32) * weight
    assert acc is not None

    # Gentle handheld breathing + jitter crop
    ox = int(np.clip(12 + round(4.0 * np.sin(t_sec * 0.7)) + jitter_xy[0], 0, 24))
    oy = int(np.clip(12 + round(3.0 * np.cos(t_sec * 0.55)) + jitter_xy[1], 0, 24))
    frame = acc[oy : oy + h, ox : ox + w].copy()

    # Subtle warm lighting & sensor grain
    frame = np.clip(frame + lighting_shift * 2.5 + rng.normal(0, 1.5, size=frame.shape), 0, 255).astype(np.uint8)

    # Subtle realistic steam/heat shimmer & active gesture motion cue
    if state_name in ("moisture_release", "milk_simmering", "thickening_khoya"):
        alpha = 0.06 if state_name == "milk_simmering" else 0.03
        haze = np.full_like(frame, 238)
        frame = cv2.addWeighted(frame, 1.0 - alpha, haze, alpha, 0)

    if active_event is not None:
        prog = float(np.clip((t_sec - active_event.action_start_s) / max(0.2, active_event.action_end_s - active_event.action_start_s), 0.0, 1.0))
        cx, cy = w // 2, h // 2
        if active_event.action_type == "liquid_pour" and active_event.ingredient == "milk":
            # Soft milk pour highlight into center of pan
            overlay = frame.copy()
            r = int(min(w, h) * (0.08 + 0.14 * prog))
            cv2.circle(overlay, (cx, cy), r, (242, 246, 250), -1)
            frame = cv2.addWeighted(frame, 0.55, overlay, 0.45, 0)
        elif active_event.action_type in ("spoon_scoop", "pinch_sprinkle", "dry_dump", "stir_saute"):
            # Subtle motion blur / specular stir shimmer inside kadhai
            ang = prog * 2.5 * np.pi
            sx = int(cx + min(w, h) * 0.18 * np.cos(ang))
            sy = int(cy + min(w, h) * 0.18 * np.sin(ang))
            overlay = frame.copy()
            cv2.circle(overlay, (sx, sy), max(8, w // 24), (210, 225, 240), -1)
            frame = cv2.addWeighted(frame, 0.72, overlay, 0.28, 0)

    return frame


def _draw_cooking_frame(
    rng: np.random.Generator,
    w: int,
    h: int,
    state_name: str,
    active_event: ScheduledEvent | None,
    t_sec: float,
    lighting_shift: float,
    jitter_xy: Tuple[int, int],
) -> np.ndarray:
    """Render a realistic overhead kadhai cooking frame (photorealistic stages if available, else procedural)."""
    photo = _draw_photorealistic_frame(rng, w, h, state_name, active_event, t_sec, lighting_shift, jitter_xy)
    if photo is not None:
        return photo
    # Warm stone/teak countertop gradient with subtle grain
    base_bg = np.clip(np.array([46, 54, 68], dtype=np.float32) + lighting_shift * 12, 20, 220)
    y_idx = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    x_idx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    vignette = 1.0 - 0.22 * (x_idx ** 2 + y_idx ** 2)
    grain = rng.normal(0, 3.0, size=(h, w, 1)).astype(np.float32)
    frame = np.clip(base_bg[None, None, :] * vignette[:, :, None] + grain, 0, 255).astype(np.uint8)

    cx = w // 2 + jitter_xy[0]
    cy = h // 2 + jitter_xy[1]
    pan_r = int(min(w, h) * 0.38)

    # Subtle blue-orange gas burner glow peeking under kadhai
    cv2.circle(frame, (cx, cy), pan_r + 14, (85, 68, 42), 3)
    # Brushed steel kadhai ears (left & right handles)
    cv2.ellipse(frame, (cx - pan_r - 9, cy), (10, 18), 0, 90, 270, (168, 172, 178), 4)
    cv2.ellipse(frame, (cx + pan_r + 9, cy), (10, 18), 0, -90, 90, (168, 172, 178), 4)

    # Shaded kadhai body & rim
    cv2.circle(frame, (cx, cy), pan_r + 10, (158, 162, 168), -1)
    cv2.circle(frame, (cx, cy), pan_r + 6, (120, 124, 130), 2)
    cv2.circle(frame, (cx, cy), pan_r, (34, 36, 40), -1)
    cv2.circle(frame, (cx, cy), pan_r - 3, (46, 48, 52), 2)

    pal = _STATE_PALETTES[state_name]
    base_bgr = np.clip(np.array(pal["bgr"], dtype=np.float32) + lighting_shift * 12.0, 10, 245)
    content_r = max(16, int(min(w, h) * pal["radius"]))

    # Textured carrot/halwa mass inside pan with radial shading
    y_grid, x_grid = np.ogrid[:h, :w]
    dist = np.sqrt((x_grid - cx) ** 2 + (y_grid - cy) ** 2)
    mask = dist <= content_r
    radial_shade = np.clip(1.06 - 0.18 * (dist / max(1.0, float(content_r))) ** 2, 0.78, 1.08)

    noise = rng.normal(0, 15 if state_name != "milk_simmering" else 8, size=(h, w, 3)).astype(np.float32)
    content_layer = np.clip(base_bgr[None, None, :] * radial_shade[:, :, None] + noise, 0, 255).astype(np.uint8)
    frame[mask] = content_layer[mask]

    # Grated carrot strand texture (short organic shreds)
    num_strands = 48 if state_name != "milk_simmering" else 22
    for _ in range(num_strands):
        ang = rng.uniform(0, 2 * np.pi)
        rad = rng.uniform(0, content_r * 0.85)
        sx = int(cx + rad * np.cos(ang))
        sy = int(cy + rad * np.sin(ang))
        theta = rng.uniform(0, np.pi)
        dx = int(4 * np.cos(theta))
        dy = int(4 * np.sin(theta))
        strand_c = (int(min(255, base_bgr[0] + 15)), int(min(255, base_bgr[1] + 28)), int(min(255, base_bgr[2] + 24)))
        cv2.line(frame, (sx - dx, sy - dy), (sx + dx, sy + dy), strand_c, 1)

    # Milk froth / simmering bubbles
    if pal["milk"] > 0.1:
        num_bubbles = int(pal["milk"] * 30)
        for _ in range(num_bubbles):
            ang = rng.uniform(0, 2 * np.pi)
            rad = rng.uniform(0, content_r * 0.85)
            bx = int(cx + rad * np.cos(ang))
            by = int(cy + rad * np.sin(ang))
            cv2.circle(frame, (bx, by), int(rng.integers(2, 6)), (236, 242, 248), -1)

    # Specular ghee gloss spots (key cue for ready_for_milk_glossy & ghee_separation_done)
    for _ in range(pal["gloss"]):
        ang = rng.uniform(0, 2 * np.pi)
        rad = rng.uniform(0, content_r * 0.88)
        gx = int(cx + rad * np.cos(ang))
        gy = int(cy + rad * np.sin(ang))
        cv2.circle(frame, (gx, gy), int(rng.integers(1, 3)), (225, 245, 255), -1)

    # Ghee ring along edge when done
    if state_name == "ghee_separation_done":
        cv2.circle(frame, (cx, cy), content_r + 2, (45, 195, 240), 2)

    # Active physical gesture / pour / stir rendering
    if active_event is not None:
        prog = (t_sec - active_event.action_start_s) / max(0.2, active_event.action_end_s - active_event.action_start_s)
        prog = float(np.clip(prog, 0.0, 1.0))
        act = active_event.action_type

        if act == "pinch_sprinkle":
            hx = int(cx + pan_r * (0.75 - 0.55 * np.sin(prog * np.pi)))
            hy = int(cy - pan_r * 0.35)
            cv2.ellipse(frame, (hx + 10, hy - 6), (17, 11), -25, 0, 360, (112, 152, 214), -1)
            cv2.ellipse(frame, (hx - 4, hy + 2), (7, 5), -15, 0, 360, (124, 164, 222), -1)
            for _ in range(7):
                sx = int(cx + rng.integers(-18, 18))
                sy = int(cy + rng.integers(-18, 18))
                cv2.circle(frame, (sx, sy), 2, (52, 78, 42), -1)

        elif act == "spoon_scoop":
            sx = int(cx + pan_r * (0.95 - 0.72 * np.sin(prog * np.pi)))
            sy = int(cy - 8)
            cv2.line(frame, (sx + 48, sy - 14), (sx, sy), (195, 198, 204), 5)
            cv2.ellipse(frame, (sx, sy), (13, 8), 10, 0, 360, (210, 214, 220), -1)
            cv2.ellipse(frame, (sx + 26, sy - 8), (12, 8), -15, 0, 360, (118, 158, 215), -1)
            drop_color = (70, 215, 245) if active_event.ingredient == "ghee" else (240, 242, 245)
            cv2.circle(frame, (cx + int(rng.integers(-6, 6)), cy + int(rng.integers(-6, 6))), int(4 + 6 * prog), drop_color, -1)

        elif act == "liquid_pour":
            kx, ky = cx + int(pan_r * 0.42), cy - int(pan_r * 0.52)
            cv2.ellipse(frame, (kx, ky), (24, 16), -30, 0, 360, (192, 196, 202), -1)
            cv2.ellipse(frame, (kx, ky), (20, 12), -30, 0, 360, (230, 236, 242), 1)
            cv2.ellipse(frame, (kx + 18, ky - 8), (16, 11), -15, 0, 360, (120, 160, 215), -1)
            stream_color = (238, 242, 248) if active_event.ingredient == "milk" else (55, 210, 245)
            stream_w = 5 if active_event.quantity_bucket >= 3 else 3
            cv2.line(frame, (kx - 8, ky + 8), (cx, cy), stream_color, stream_w)
            pool_r = int((12 + 22 * prog) * (1.4 if active_event.quantity_bucket >= 3 else 0.7))
            cv2.circle(frame, (cx, cy), pool_r, stream_color, -1)

        elif act == "dry_dump":
            bx, by = cx - int(pan_r * 0.45), cy - int(pan_r * 0.45)
            cv2.ellipse(frame, (bx, by), (28, 18), 25, 0, 360, (182, 186, 192), -1)
            cv2.ellipse(frame, (bx - 20, by - 10), (17, 12), 10, 0, 360, (118, 158, 215), -1)
            pile_color = (45, 130, 240) if active_event.ingredient == "carrots" else (210, 220, 235)
            pile_r = int(16 + 24 * prog)
            cv2.circle(frame, (cx, cy), pile_r, pile_color, -1)

        elif act == "stir_saute":
            ang = prog * 2.5 * np.pi
            px = int(cx + content_r * 0.55 * np.cos(ang))
            py = int(cy + content_r * 0.55 * np.sin(ang))
            cv2.line(frame, (px + 42, py - 38), (px, py), (185, 190, 196), 4)
            cv2.rectangle(frame, (px - 6, py - 6), (px + 6, py + 6), (204, 208, 214), -1)
            cv2.ellipse(frame, (px + 38, py - 34), (11, 8), -30, 0, 360, (118, 158, 215), -1)

    # Subtle steam haze overlay
    if pal["steam"] > 0.05:
        haze = np.full_like(frame, 235)
        frame = cv2.addWeighted(frame, 1.0 - pal["steam"], haze, pal["steam"], 0)

    return frame


def _build_episode_script(rng: np.random.Generator, duration_s: float = 32.0) -> Tuple[List[Tuple[float, float, str]], List[ScheduledEvent]]:
    """Create a realistic asynchronous cooking timeline with state transitions & vague cues."""
    state_schedule = [
        (0.0, 5.5, "raw_prep"),
        (5.5, 11.5, "moisture_release"),
        (11.5, 16.5, "ready_for_milk_glossy"),
        (16.5, 22.5, "milk_simmering"),
        (22.5, 27.5, "thickening_khoya"),
        (27.5, duration_s, "ghee_separation_done"),
    ]

    vague_templates = [
        ("spoon_scoop", "ghee", 2, (16.0, 28.0), "Ab kadhai mein thoda sa desi ghee daal do"),
        ("dry_dump", "carrots", 4, (140.0, 220.0), "Isme gajar bhar ke daal ke achhe se chalao"),
        ("stir_saute", "carrots", -1, 0.0, "Isko tab tak bhoono jab tak paani sookh ke chamak na aa jaye"),
        ("liquid_pour", "milk", 4, (130.0, 210.0), "Dekho gajar chamakne lagi ab isme doodh daalenge"),
        ("spoon_scoop", "sugar", 3, (55.0, 85.0), "Ab thodi si cheeni ya aadhi katori swaad anusaar daalo"),
        ("pinch_sprinkle", "cardamom", 0, (0.6, 1.4), "Bas ek chutki elaichi powder upar se daal do"),
        ("dry_dump", "nuts", 2, (18.0, 30.0), "Thoda sa kaju badam mutthi bhar upar daal ke milao"),
    ]
    # Also vary phrases for generalization
    alt_ghee = [
        (1, (3.0, 5.5), "Zara sa ek chammach ghee aur daal do"),
        (2, (15.0, 26.0), "Thoda sa ghee andaaze se daal do"),
        (3, (50.0, 80.0), "Ek katori ghee daal ke bhoono"),
    ]

    events: List[ScheduledEvent] = []
    # 5 core live events + 1 retrospective chatter + 1 silent action per episode
    slots = [2.2, 7.2, 13.5, 17.5, 24.0]
    chosen_indices = [0, 2, 3, 4, 5] if rng.random() < 0.5 else [0, 1, 3, 4, 6]

    for slot_t, tmpl_idx in zip(slots, chosen_indices):
        act, ing, bucket, vol_rng, text = vague_templates[tmpl_idx]
        if ing == "ghee" and rng.random() < 0.65:
            bucket, vol_rng, text = alt_ghee[int(rng.integers(0, len(alt_ghee)))]

        dur = float(rng.uniform(1.1, 2.5))
        act_start = max(0.4, slot_t + float(rng.uniform(-0.8, 0.8)))
        act_end = min(duration_s - 0.5, act_start + dur)
        # Asynchronous speech offset between -2.8s and +2.8s!
        speech_offset = float(rng.uniform(-2.8, 2.8))
        sp_start = float(np.clip(act_start + speech_offset, 0.2, duration_s - 2.2))
        sp_end = min(duration_s - 0.2, sp_start + float(rng.uniform(1.5, 2.4)))
        vol_ml = float(rng.uniform(*vol_rng)) if bucket >= 0 else 0.0

        events.append(
            ScheduledEvent(
                action_type=act,
                ingredient=ing,
                quantity_bucket=bucket,
                volume_ml=vol_ml,
                action_start_s=act_start,
                action_end_s=act_end,
                speech_text=text,
                speech_start_s=sp_start,
                speech_end_s=sp_end,
                is_live=True,
            )
        )

    # Add 1 retrospective chatter utterance (no action should align to it!)
    retro_t = float(rng.uniform(9.0, 12.0))
    events.append(
        ScheduledEvent(
            action_type="none",
            ingredient="carrots",
            quantity_bucket=-1,
            volume_ml=0.0,
            action_start_s=retro_t,
            action_end_s=retro_t,
            speech_text=rng.choice(
                [
                    "Pehle maine subah hi gajar achhe se ghis liya tha",
                    "Kal raat maine badam pehle hi bhigo diya tha",
                ]
            ),
            speech_start_s=retro_t,
            speech_end_s=retro_t + 2.0,
            is_live=False,
        )
    )

    # Add 1 silent action near end (e.g. silent cardamom pinch or stir)
    silent_t = 29.2
    events.append(
        ScheduledEvent(
            action_type="pinch_sprinkle",
            ingredient="cardamom",
            quantity_bucket=0,
            volume_ml=1.0,
            action_start_s=silent_t,
            action_end_s=silent_t + 1.3,
            speech_text="",
            speech_start_s=silent_t,
            speech_end_s=silent_t,
            is_live=True,
            is_silent=True,
        )
    )

    return state_schedule, events


def render_cooking_episode(
    out_dir: str,
    episode_id: str,
    seed: int,
    duration_s: float = 32.0,
    fps: float = 10.0,
    width: int = 256,
    height: int = 192,
) -> Dict[str, Any]:
    """Render an MP4 video + transcript JSON + ground-truth annotation JSON for one episode."""
    rng = np.random.default_rng(seed)
    base = Path(out_dir)
    base.mkdir(parents=True, exist_ok=True)

    video_path = base / f"{episode_id}.mp4"
    transcript_path = base / f"{episode_id}_transcript.json"
    gt_path = base / f"{episode_id}_gt.json"

    state_schedule, events = _build_episode_script(rng, duration_s=duration_s)
    lighting_shift = float(rng.uniform(-1.0, 1.0))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))
    total_frames = int(round(duration_s * fps))

    for idx in range(total_frames):
        t = idx / fps
        state_name = "raw_prep"
        for s_t, e_t, st in state_schedule:
            if s_t <= t <= e_t:
                state_name = st
                break

        active = None
        for ev in events:
            if ev.action_type != "none" and ev.action_start_s <= t <= ev.action_end_s:
                active = ev
                break

        jitter = (int(rng.integers(-2, 3)), int(rng.integers(-2, 3)))
        frame = _draw_cooking_frame(rng, width, height, state_name, active, t, lighting_shift, jitter)
        writer.write(frame)

    writer.release()

    utterances = [
        _make_utterance_with_words(ev.speech_start_s, ev.speech_end_s, ev.speech_text)
        for ev in sorted(events, key=lambda e: e.speech_start_s)
        if not ev.is_silent and ev.speech_text
    ]
    transcript_path.write_text(json.dumps(utterances, indent=2), encoding="utf-8")

    gt_payload = {
        "episode_id": episode_id,
        "video_path": str(video_path),
        "transcript_path": str(transcript_path),
        "duration_s": duration_s,
        "state_schedule": [
            {"start_s": s, "end_s": e, "state": st, "state_idx": COOKING_STATES.index(st)}
            for s, e, st in state_schedule
        ],
        "events": [
            {
                "action_type": ev.action_type,
                "action_idx": ACTION_TYPES.index(ev.action_type),
                "ingredient": ev.ingredient,
                "quantity_bucket": ev.quantity_bucket,
                "volume_ml": round(ev.volume_ml, 2),
                "action_start_s": round(ev.action_start_s, 3),
                "action_end_s": round(ev.action_end_s, 3),
                "action_mid_s": round(0.5 * (ev.action_start_s + ev.action_end_s), 3),
                "speech_text": ev.speech_text,
                "speech_start_s": round(ev.speech_start_s, 3),
                "speech_end_s": round(ev.speech_end_s, 3),
                "is_live": ev.is_live,
                "is_silent": ev.is_silent,
            }
            for ev in events
        ],
    }
    gt_path.write_text(json.dumps(gt_payload, indent=2), encoding="utf-8")
    return gt_payload


def generate_benchmark_suite(
    root_dir: str,
    num_train: int = 18,
    num_val: int = 6,
    base_seed: int = 100,
) -> Dict[str, List[Dict[str, Any]]]:
    """Generate train & validation/test MP4 cooking episodes."""
    root = Path(root_dir)
    train_meta = [
        render_cooking_episode(str(root / "train"), f"ep_train_{i:02d}", seed=base_seed + i)
        for i in range(num_train)
    ]
    val_meta = [
        render_cooking_episode(str(root / "val"), f"ep_val_{i:02d}", seed=base_seed + 1000 + i)
        for i in range(num_val)
    ]
    manifest = {"train": train_meta, "val": val_meta}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
