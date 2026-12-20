"""End-to-end inference pipeline turning Dadi's cooking video into a beginner-friendly recipe."""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from andaaz_se.config import (
    ACTION_TYPES,
    COOKING_STATES,
    QUANTITY_BUCKETS,
    STATE_HUMAN_GUIDES,
    AndaazConfig,
)
from andaaz_se.features.audio_text import (
    TranscriptCue,
    encode_text_bow_indices,
    extract_cues_from_transcript,
    extract_lexical_prior,
    load_transcript,
    transcribe_with_whisper_if_available,
)
from andaaz_se.features.video_features import (
    VideoTimeline,
    detect_silent_motion_peaks,
    export_subclip_gif,
    export_subclip_mp4,
    extract_keyframe_image,
    extract_video_timeline,
    slice_temporal_window,
)
from andaaz_se.model import AndaazMultimodalModel


@dataclass
class AlignedStep:
    step_number: int
    source: str  # "spoken_cue" | "silent_visual_action"
    ingredient: str
    action_type: str
    spoken_quote: str
    trigger_phrase: str
    speech_time_s: float
    aligned_start_s: float
    aligned_end_s: float
    aligned_peak_s: float
    temporal_shift_s: float
    alignment_confidence: float
    quantity_bucket: Optional[str]
    calibrated_measure: Optional[str]
    approx_ml: Optional[float]
    ml_range: Optional[Tuple[float, float]]
    cooking_state: str
    sensory_cue: str
    keyframe_path: Optional[str]
    evidence_clip_path: Optional[str]
    evidence_gif_path: Optional[str] = None


class AndaazRecipePipeline:
    """Runs trained AndaazMultimodalModel on a cooking video + transcript."""

    def __init__(self, checkpoint_path: str = "checkpoints/andaaz_model.pt", device: str = "cpu"):
        self.device = torch.device(device)
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        cfg_dict = ckpt.get("config", {})
        self.cfg = AndaazConfig(**{k: v for k, v in cfg_dict.items() if hasattr(AndaazConfig, k)})
        self.model = AndaazMultimodalModel(self.cfg).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        self.val_metrics = ckpt.get("val_metrics", {})

    @torch.no_grad()
    def _infer_window(self, win_feats: np.ndarray, text: str) -> Dict[str, Any]:
        video_t = torch.from_numpy(win_feats).unsqueeze(0).to(self.device)
        tok_t = torch.from_numpy(
            encode_text_bow_indices(text, vocab_size=self.cfg.text_vocab_size)
        ).unsqueeze(0).to(self.device)
        prior_t = torch.from_numpy(extract_lexical_prior(text)).unsqueeze(0).to(self.device)

        out = self.model(video_t, tok_t, prior_t)
        align_probs = out["align_probs"].squeeze(0).cpu().numpy()
        live_prob = float(torch.sigmoid(out["live_action_logit"]).item())
        action_idx = int(out["action_logits"].argmax(dim=-1).item())
        qty_probs = torch.softmax(out["quantity_logits"], dim=-1).squeeze(0).cpu().numpy()
        qty_idx = int(qty_probs.argmax())
        vol_mu = float(out["vol_mean_log_ml"].item())
        vol_std = float(out["vol_std_log_ml"].item())
        state_idx = int(out["state_logits"].argmax(dim=-1).item())

        return {
            "align_probs": align_probs,
            "live_prob": live_prob,
            "action_type": ACTION_TYPES[action_idx],
            "qty_idx": qty_idx,
            "qty_conf": float(qty_probs[qty_idx]),
            "approx_ml": round(math.exp(vol_mu), 1),
            "ml_low": round(math.exp(vol_mu - 1.2 * vol_std), 1),
            "ml_high": round(math.exp(vol_mu + 1.2 * vol_std), 1),
            "cooking_state": COOKING_STATES[state_idx],
        }

    @torch.no_grad()
    def _detect_state_checkpoints(
        self,
        timeline: VideoTimeline,
        video_path: str,
        assets_dir: Path,
    ) -> List[Dict[str, Any]]:
        """Scan full video timeline to locate key sensory checkpoints (e.g. ready_for_milk_glossy)."""
        feat_t = torch.from_numpy(timeline.features).to(self.device)
        probs, pred_states = self.model.predict_timeline_states(feat_t)
        probs_np = probs.cpu().numpy()
        pred_np = pred_states.cpu().numpy()

        checkpoints: List[Dict[str, Any]] = []
        seen_states = set()
        for idx, state_id in enumerate(pred_np):
            state_name = COOKING_STATES[int(state_id)]
            conf = float(probs_np[idx, int(state_id)])
            if state_name in ("moisture_release", "ready_for_milk_glossy", "thickening_khoya", "ghee_separation_done"):
                if state_name not in seen_states and conf >= 0.45:
                    # Pick highest-confidence, low-motion frame so pan contents are unobstructed
                    same_mask = np.where(pred_np == state_id)[0]
                    clean_score = probs_np[same_mask, int(state_id)] - 0.35 * timeline.motion_scores[same_mask]
                    best_idx = int(same_mask[np.argmax(clean_score)])
                    ts = float(timeline.timestamps[best_idx])
                    kf_path = extract_keyframe_image(
                        video_path, ts, str(assets_dir / f"checkpoint_{state_name}.png")
                    )
                    checkpoints.append(
                        {
                            "state": state_name,
                            "timestamp_s": round(ts, 2),
                            "confidence": round(float(probs_np[best_idx, int(state_id)]), 3),
                            "visual_guide": STATE_HUMAN_GUIDES[state_name],
                            "keyframe_path": kf_path,
                        }
                    )
                    seen_states.add(state_name)
        return checkpoints

    def process_video(
        self,
        video_path: str,
        transcript_path: Optional[str] = None,
        out_dir: str = "outputs/demo_recipe",
        export_clips: bool = True,
    ) -> Dict[str, Any]:
        """Run full multimodal alignment, quantity calibration, and recipe synthesis."""
        out_root = Path(out_dir)
        assets_dir = out_root / "assets"
        assets_dir.mkdir(parents=True, exist_ok=True)

        timeline = extract_video_timeline(video_path, sample_fps=self.cfg.sample_fps)
        analysis_mode = "multimodal_transcript"
        if transcript_path:
            utterances = load_transcript(transcript_path)
        else:
            try:
                utterances = transcribe_with_whisper_if_available(video_path)
                analysis_mode = "multimodal_asr"
            except (RuntimeError, ImportError, OSError):
                utterances = []
                analysis_mode = "visual_only_no_asr"

        cues: List[TranscriptCue] = extract_cues_from_transcript(utterances)
        aligned_steps: List[AlignedStep] = []
        retrospective_notes: List[Dict[str, Any]] = []
        occupied_intervals: List[Tuple[float, float]] = []

        for cue_num, cue in enumerate(cues, start=1):
            win_feats, win_times = slice_temporal_window(
                timeline,
                center_s=cue.anchor_time_s,
                half_window_s=self.cfg.window_half_sec,
                num_slots=self.cfg.alignment_steps,
            )
            pred = self._infer_window(win_feats, cue.full_text)

            if pred["live_prob"] < 0.5 or cue.is_retrospective:
                retrospective_notes.append(
                    {
                        "time_s": round(cue.anchor_time_s, 2),
                        "text": cue.full_text,
                        "reason": "Filtered retrospective/prep commentary (not aligned to current pan frame).",
                    }
                )
                continue

            peak_idx = int(np.argmax(pred["align_probs"]))
            peak_t = float(win_times[peak_idx])
            align_conf = float(pred["align_probs"][peak_idx])
            start_t = max(0.0, peak_t - 1.1)
            end_t = min(timeline.duration_s, peak_t + 1.1)
            occupied_intervals.append((start_t, end_t))

            is_addition = pred["action_type"] not in ("none", "stir_saute")
            bucket_info = QUANTITY_BUCKETS[pred["qty_idx"]] if is_addition else None

            kf_path: Optional[str] = None
            clip_path: Optional[str] = None
            gif_path: Optional[str] = None
            if export_clips:
                step_tag = f"step_{len(aligned_steps) + 1:02d}"
                kf_path = extract_keyframe_image(
                    video_path, peak_t, str(assets_dir / f"{step_tag}_keyframe.png")
                )
                clip_path = export_subclip_mp4(
                    video_path,
                    max(0.0, peak_t - 1.5),
                    min(timeline.duration_s, peak_t + 1.5),
                    str(assets_dir / f"{step_tag}_evidence.mp4"),
                )
                gif_path = export_subclip_gif(
                    video_path,
                    max(0.0, peak_t - 1.5),
                    min(timeline.duration_s, peak_t + 1.5),
                    str(assets_dir / f"{step_tag}_evidence.gif"),
                )

            aligned_steps.append(
                AlignedStep(
                    step_number=len(aligned_steps) + 1,
                    source="spoken_cue",
                    ingredient=cue.ingredient,
                    action_type=pred["action_type"],
                    spoken_quote=cue.full_text,
                    trigger_phrase=cue.trigger_phrase,
                    speech_time_s=round(cue.anchor_time_s, 2),
                    aligned_start_s=round(start_t, 2),
                    aligned_end_s=round(end_t, 2),
                    aligned_peak_s=round(peak_t, 2),
                    temporal_shift_s=round(peak_t - cue.anchor_time_s, 2),
                    alignment_confidence=round(align_conf, 3),
                    quantity_bucket=str(bucket_info["label"]) if bucket_info else None,
                    calibrated_measure=str(bucket_info["display"]) if bucket_info else None,
                    approx_ml=pred["approx_ml"] if is_addition else None,
                    ml_range=(pred["ml_low"], pred["ml_high"]) if is_addition else None,
                    cooking_state=pred["cooking_state"],
                    sensory_cue=STATE_HUMAN_GUIDES[pred["cooking_state"]],
                    keyframe_path=kf_path,
                    evidence_clip_path=clip_path,
                    evidence_gif_path=gif_path,
                )
            )

        # Catch silent actions (hand enters pan without any speech, or visual-only mode)
        visual_only = len(utterances) == 0
        silent_thresh = min(self.cfg.silent_motion_threshold, 0.14) if visual_only else self.cfg.silent_motion_threshold
        min_gap = max(1.5, min(3.0, timeline.duration_s / 5.0)) if visual_only else 3.0
        silent_peaks = detect_silent_motion_peaks(
            timeline,
            occupied_intervals=occupied_intervals,
            threshold=silent_thresh,
            min_gap_s=min_gap,
        )
        if visual_only and not silent_peaks and timeline.duration_s > 0.5:
            # Adaptive fallback for smooth/short clips: sample 2-3 representative moments
            n_samples = 3 if timeline.duration_s >= 5.0 else 2
            for frac in np.linspace(0.22, 0.78, n_samples):
                t_c = float(timeline.duration_s * frac)
                silent_peaks.append((max(0.0, t_c - 1.0), min(timeline.duration_s, t_c + 1.2), 0.25))

        for s_start, s_end, _score in silent_peaks:
            mid_t = 0.5 * (s_start + s_end)
            win_feats, _ = slice_temporal_window(
                timeline,
                center_s=mid_t,
                half_window_s=self.cfg.window_half_sec,
                num_slots=self.cfg.alignment_steps,
            )
            pred = self._infer_window(win_feats, "silent pan action")
            if pred["action_type"] == "none":
                if not visual_only:
                    continue
                pred["action_type"] = "stir_saute"
            is_addition = pred["action_type"] != "stir_saute"
            bucket_info = QUANTITY_BUCKETS[pred["qty_idx"]] if is_addition else None
            kf_path = (
                extract_keyframe_image(
                    video_path, mid_t, str(assets_dir / f"silent_{len(aligned_steps) + 1:02d}_keyframe.png")
                )
                if export_clips
                else None
            )
            gif_path = (
                export_subclip_gif(
                    video_path,
                    max(0.0, mid_t - 1.2),
                    min(timeline.duration_s, mid_t + 1.2),
                    str(assets_dir / f"silent_{len(aligned_steps) + 1:02d}_evidence.gif"),
                )
                if export_clips
                else None
            )
            aligned_steps.append(
                AlignedStep(
                    step_number=len(aligned_steps) + 1,
                    source="silent_visual_action",
                    ingredient="unspoken_addition" if is_addition else "pan_contents",
                    action_type=pred["action_type"],
                    spoken_quote="(Silent action detected visually — Dadi did not narrate this step)",
                    trigger_phrase="[visual_motion_spike]",
                    speech_time_s=round(mid_t, 2),
                    aligned_start_s=round(s_start, 2),
                    aligned_end_s=round(s_end, 2),
                    aligned_peak_s=round(mid_t, 2),
                    temporal_shift_s=0.0,
                    alignment_confidence=0.75,
                    quantity_bucket=str(bucket_info["label"]) if bucket_info else None,
                    calibrated_measure=str(bucket_info["display"]) if bucket_info else None,
                    approx_ml=pred["approx_ml"] if is_addition else None,
                    ml_range=(pred["ml_low"], pred["ml_high"]) if is_addition else None,
                    cooking_state=pred["cooking_state"],
                    sensory_cue=STATE_HUMAN_GUIDES[pred["cooking_state"]],
                    keyframe_path=kf_path,
                    evidence_clip_path=None,
                    evidence_gif_path=gif_path,
                )
            )

        # Chronological sort by aligned physical action time
        aligned_steps.sort(key=lambda s: s.aligned_peak_s)
        for i, st in enumerate(aligned_steps, start=1):
            st.step_number = i

        checkpoints = self._detect_state_checkpoints(timeline, video_path, assets_dir)

        ingredients_table = [
            {
                "ingredient": st.ingredient,
                "dadi_phrase": st.trigger_phrase,
                "calibrated_measure": st.calibrated_measure,
                "approx_ml": st.approx_ml,
                "ml_range": st.ml_range,
                "aligned_peak_s": st.aligned_peak_s,
                "evidence_clip_path": st.evidence_clip_path,
                "evidence_gif_path": st.evidence_gif_path,
            }
            for st in aligned_steps
            if st.calibrated_measure is not None
        ]

        raw_transcript_baseline = [
            {
                "start_s": round(u.start_s, 2),
                "end_s": round(u.end_s, 2),
                "text": u.text,
            }
            for u in utterances
        ]

        recipe_payload = {
            "title": "Dadi's Gajar Ka Halwa (Andaaz Se Calibrated)"
            if not visual_only
            else "Uploaded Cooking Session (Visual-Only Analysis)",
            "analysis_mode": analysis_mode,
            "video_path": video_path,
            "duration_s": round(timeline.duration_s, 2),
            "ingredients": ingredients_table,
            "steps": [asdict(s) for s in aligned_steps],
            "sensory_checkpoints": checkpoints,
            "filtered_retrospective_notes": retrospective_notes,
            "raw_transcript_baseline": raw_transcript_baseline,
        }

        (out_root / "recipe.json").write_text(json.dumps(recipe_payload, indent=2), encoding="utf-8")
        md_text = self._render_markdown(recipe_payload)
        (out_root / "recipe.md").write_text(md_text, encoding="utf-8")
        return recipe_payload

    @staticmethod
    def _render_markdown(recipe: Dict[str, Any]) -> str:
        lines = [
            f"# {recipe['title']}",
            "",
            "## Ingredients (Dadi-to-Grams Translator)",
            "",
            "| Ingredient | Dadi Said | Calibrated Measure | Est. Volume | Aligned Action Time |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
        for ing in recipe["ingredients"]:
            ml_lo, ml_hi = ing["ml_range"]
            lines.append(
                f"| **{ing['ingredient'].title()}** | *\"{ing['dadi_phrase']}\"* | "
                f"`{ing['calibrated_measure']}` | ~{ing['approx_ml']} ml ({ml_lo}-{ml_hi} ml) | "
                f"{ing['aligned_peak_s']:.1f}s |"
            )

        lines.extend(["", "## Step-by-Step Recipe with Visual Cues", ""])
        for st in recipe["steps"]:
            shift_dir = "after speech" if st["temporal_shift_s"] >= 0 else "before speech"
            lines.append(
                f"### Step {st['step_number']}: {st['action_type'].replace('_', ' ').title()} ({st['ingredient']})"
            )
            lines.append(f"- **Dadi's Commentary:** \"{st['spoken_quote']}\" *(spoken at {st['speech_time_s']:.1f}s)*")
            lines.append(
                f"- **Visual Action Alignment:** `{st['aligned_start_s']:.1f}s - {st['aligned_end_s']:.1f}s` "
                f"({abs(st['temporal_shift_s']):.1f}s {shift_dir})"
            )
            if st["calibrated_measure"]:
                lines.append(f"- **Calibrated Quantity:** **{st['calibrated_measure']}** (~{st['approx_ml']} ml)")
            lines.append(f"- **What the Pan Should Look Like (`{st['cooking_state']}`):** {st['sensory_cue']}")
            lines.append("")

        if recipe["sensory_checkpoints"]:
            lines.extend(["## Critical Sensory Checkpoints", ""])
            for cp in recipe["sensory_checkpoints"]:
                lines.append(
                    f"- **`{cp['state']}` at {cp['timestamp_s']:.1f}s** (conf {cp['confidence']:.2f}): "
                    f"{cp['visual_guide']} -> `{cp['keyframe_path']}`"
                )

        if recipe["filtered_retrospective_notes"]:
            lines.extend(["", "## Filtered Retrospective Prep Chatter", ""])
            for note in recipe["filtered_retrospective_notes"]:
                lines.append(f"- ({note['time_s']:.1f}s) \"{note['text']}\"")

        return "\n".join(lines)


def refine_recipe_with_bedrock(
    recipe_payload: Dict[str, Any],
    model_id: Optional[str] = None,
    region_name: Optional[str] = None,
) -> str:
    """Optional Amazon Bedrock (Nova) polish hook for turning structured JSON into narrative prose."""
    import os

    try:
        import boto3  # type: ignore
    except ImportError as exc:
        raise RuntimeError("Install boto3 (`pip install boto3`) to call Amazon Bedrock.") from exc

    resolved_model = model_id or os.environ.get("VISION_MODEL_ID", "apac.amazon.nova-pro-v1:0")
    resolved_region = region_name or os.environ.get("BEDROCK_REGION") or os.environ.get("AWS_REGION")
    client = boto3.client("bedrock-runtime", region_name=resolved_region) if resolved_region else boto3.client("bedrock-runtime")
    prompt = (
        "Convert this calibrated Andaaz Se recipe JSON into warm, crystal-clear instructions for a "
        "first-time cook. Keep every exact calibrated measurement and visual checkpoint intact.\n\n"
        + json.dumps(recipe_payload, indent=2)
    )
    resp = client.converse(
        modelId=resolved_model,
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"temperature": 0.2, "maxTokens": 1200},
    )
    return resp["output"]["message"]["content"][0]["text"]
