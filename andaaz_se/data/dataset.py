"""PyTorch Dataset converting annotated cooking episodes into aligned temporal windows."""

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import Dataset

from andaaz_se.config import COOKING_STATES, AndaazConfig
from andaaz_se.features.audio_text import (
    Utterance,
    WordToken,
    encode_text_bow_indices,
    extract_cues_from_transcript,
    extract_lexical_prior,
)
from andaaz_se.features.video_features import VideoTimeline, extract_video_timeline, slice_temporal_window


def _state_at_time(state_schedule: List[Dict[str, Any]], t_sec: float) -> int:
    for seg in state_schedule:
        if seg["start_s"] <= t_sec <= seg["end_s"]:
            return int(seg["state_idx"])
    return len(COOKING_STATES) - 1 if t_sec > 0 else 0


def build_samples_from_episode(gt_meta: Dict[str, Any], cfg: AndaazConfig) -> List[Dict[str, Any]]:
    """Extract training samples from one annotated MP4 episode."""
    timeline: VideoTimeline = extract_video_timeline(gt_meta["video_path"], sample_fps=cfg.sample_fps)
    raw_utt = json.loads(Path(gt_meta["transcript_path"]).read_text(encoding="utf-8"))
    utterances = [
        Utterance(
            start_s=float(u["start_s"]),
            end_s=float(u["end_s"]),
            text=u["text"],
            words=[WordToken(**w) for w in u.get("words", [])],
        )
        for u in raw_utt
    ]
    cues = extract_cues_from_transcript(utterances)
    events = [ev for ev in gt_meta["events"] if not ev.get("is_silent", False)]

    samples: List[Dict[str, Any]] = []
    for ev in events:
        # Match corresponding extracted cue anchor time if available
        anchor_s = 0.5 * (ev["speech_start_s"] + ev["speech_end_s"])
        for cue in cues:
            if cue.full_text == ev["speech_text"]:
                anchor_s = cue.anchor_time_s
                break

        win_feats, win_times = slice_temporal_window(
            timeline,
            center_s=anchor_s,
            half_window_s=cfg.window_half_sec,
            num_slots=cfg.alignment_steps,
        )

        # Gaussian alignment target centered at ground-truth action midpoint
        action_mid_s = float(ev["action_mid_s"])
        sigma_s = 0.65
        if ev["is_live"]:
            raw_gauss = np.exp(-0.5 * ((win_times - action_mid_s) / sigma_s) ** 2)
            align_target = (raw_gauss / max(1e-6, raw_gauss.sum())).astype(np.float32)
        else:
            align_target = np.full(cfg.alignment_steps, 1.0 / cfg.alignment_steps, dtype=np.float32)

        frame_states = np.array(
            [_state_at_time(gt_meta["state_schedule"], float(ts)) for ts in win_times],
            dtype=np.int64,
        )

        qty_bucket = int(ev["quantity_bucket"])
        has_qty = 1 if qty_bucket >= 0 and ev["is_live"] else 0
        vol_ml = max(0.3, float(ev["volume_ml"])) if has_qty else 1.0

        samples.append(
            {
                "video_seq": win_feats.astype(np.float32),
                "win_times": win_times.astype(np.float32),
                "token_ids": encode_text_bow_indices(ev["speech_text"], vocab_size=cfg.text_vocab_size),
                "lexical_prior": extract_lexical_prior(ev["speech_text"]),
                "align_target": align_target,
                "is_live": 1 if ev["is_live"] else 0,
                "has_quantity": has_qty,
                "action_label": int(ev["action_idx"]),
                "quantity_label": max(0, qty_bucket),
                "volume_log_ml": float(math.log(vol_ml)),
                "frame_state_labels": frame_states,
                "anchor_s": float(anchor_s),
                "true_mid_s": action_mid_s,
            }
        )

    return samples


class AndaazWindowDataset(Dataset):
    """In-memory PyTorch Dataset of extracted multimodal cooking windows."""

    def __init__(self, episodes_meta: List[Dict[str, Any]], cfg: AndaazConfig):
        self.samples: List[Dict[str, Any]] = []
        for meta in episodes_meta:
            self.samples.extend(build_samples_from_episode(meta, cfg))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s = self.samples[idx]
        return {
            "video_seq": torch.from_numpy(s["video_seq"]),
            "win_times": torch.from_numpy(s["win_times"]),
            "token_ids": torch.from_numpy(s["token_ids"]),
            "lexical_prior": torch.from_numpy(s["lexical_prior"]),
            "align_target": torch.from_numpy(s["align_target"]),
            "is_live": torch.tensor(s["is_live"], dtype=torch.long),
            "has_quantity": torch.tensor(s["has_quantity"], dtype=torch.long),
            "action_label": torch.tensor(s["action_label"], dtype=torch.long),
            "quantity_label": torch.tensor(s["quantity_label"], dtype=torch.long),
            "volume_log_ml": torch.tensor(s["volume_log_ml"], dtype=torch.float32),
            "frame_state_labels": torch.from_numpy(s["frame_state_labels"]),
            "anchor_s": torch.tensor(s["anchor_s"], dtype=torch.float32),
            "true_mid_s": torch.tensor(s["true_mid_s"], dtype=torch.float32),
        }
