"""Unit and end-to-end integration tests for Andaaz Se."""

import json
from pathlib import Path

import numpy as np
import torch

from andaaz_se.config import AndaazConfig
from andaaz_se.data.synthetic_kitchen import render_cooking_episode
from andaaz_se.features.audio_text import (
    Utterance,
    WordToken,
    extract_cues_from_transcript,
)
from andaaz_se.features.video_features import extract_video_timeline, slice_temporal_window
from andaaz_se.losses import compute_multitask_loss
from andaaz_se.model import AndaazMultimodalModel
from andaaz_se.pipeline import AndaazRecipePipeline


def test_hinglish_cue_and_retrospective_extraction() -> None:
    utts = [
        Utterance(
            start_s=1.0,
            end_s=4.0,
            text="Ab kadhai mein thoda sa desi ghee daal do",
            words=[
                WordToken("Ab", 1.0, 1.3),
                WordToken("kadhai", 1.3, 1.7),
                WordToken("mein", 1.7, 2.0),
                WordToken("thoda", 2.0, 2.4),
                WordToken("sa", 2.4, 2.7),
                WordToken("desi", 2.7, 3.1),
                WordToken("ghee", 3.1, 3.5),
                WordToken("daal", 3.5, 3.8),
                WordToken("do", 3.8, 4.0),
            ],
        ),
        Utterance(
            start_s=6.0,
            end_s=9.0,
            text="Pehle maine subah hi gajar ghis liya tha",
        ),
        Utterance(
            start_s=10.0,
            end_s=13.0,
            text="Dekho gajar chamakne lagi ab isme doodh daalenge",
        ),
    ]
    cues = extract_cues_from_transcript(utts)
    assert len(cues) == 3
    assert cues[0].is_vague_quantifier is True
    assert cues[0].trigger_phrase == "thoda sa"
    assert cues[0].ingredient == "ghee"
    assert 1.9 <= cues[0].anchor_time_s <= 2.8
    assert cues[1].is_retrospective is True
    assert cues[2].ingredient == "milk"
    assert cues[2].is_state_cue is True


def test_model_forward_and_loss_backward() -> None:
    cfg = AndaazConfig()
    model = AndaazMultimodalModel(cfg)
    b, t = 4, cfg.alignment_steps
    batch = {
        "video_seq": torch.randn(b, t, cfg.video_feature_dim),
        "token_ids": torch.randint(0, cfg.text_vocab_size, (b, 48)),
        "lexical_prior": torch.rand(b, 12),
        "align_target": torch.softmax(torch.randn(b, t), dim=-1),
        "is_live": torch.tensor([1, 1, 0, 1]),
        "has_quantity": torch.tensor([1, 1, 0, 0]),
        "action_label": torch.tensor([2, 3, 0, 5]),
        "quantity_label": torch.tensor([2, 4, 0, 0]),
        "volume_log_ml": torch.tensor([3.0, 5.0, 0.0, 0.0]),
        "frame_state_labels": torch.randint(0, 6, (b, t)),
    }
    out = model(batch["video_seq"], batch["token_ids"], batch["lexical_prior"])
    assert out["align_probs"].shape == (b, t)
    assert torch.allclose(out["align_probs"].sum(dim=-1), torch.ones(b), atol=1e-5)

    loss, metrics = compute_multitask_loss(out, batch)
    assert loss.item() > 0
    loss.backward()
    assert "align" in metrics and "qty" in metrics


def test_end_to_end_pipeline_on_rendered_mp4(tmp_path: Path) -> None:
    ep_meta = render_cooking_episode(str(tmp_path / "ep"), "test_halwa", seed=77, duration_s=32.0, fps=8.0)
    timeline = extract_video_timeline(ep_meta["video_path"], sample_fps=2.0)
    assert timeline.features.shape[1] == 24
    win_feats, win_times = slice_temporal_window(timeline, center_s=12.0)
    assert win_feats.shape == (19, 24)
    assert len(win_times) == 19

    ckpt_path = Path("checkpoints/andaaz_model.pt")
    assert ckpt_path.exists(), "Expected trained checkpoint at checkpoints/andaaz_model.pt"

    pipe = AndaazRecipePipeline(checkpoint_path=str(ckpt_path))
    out_dir = tmp_path / "recipe_out"
    recipe = pipe.process_video(
        video_path=ep_meta["video_path"],
        transcript_path=ep_meta["transcript_path"],
        out_dir=str(out_dir),
        export_clips=True,
    )
    assert (out_dir / "recipe.json").exists()
    assert (out_dir / "recipe.md").exists()
    assert len(recipe["ingredients"]) >= 3
    assert len(recipe["filtered_retrospective_notes"]) >= 1
    assert any(cp["state"] == "ready_for_milk_glossy" for cp in recipe["sensory_checkpoints"])
    loaded = json.loads((out_dir / "recipe.json").read_text(encoding="utf-8"))
    assert loaded["steps"][0]["keyframe_path"] is not None
    assert Path(loaded["steps"][0]["keyframe_path"]).exists()
    assert loaded["steps"][0]["evidence_gif_path"] is not None
    assert Path(loaded["steps"][0]["evidence_gif_path"]).exists()


def test_fastapi_server_endpoints() -> None:
    from fastapi.testclient import TestClient
    from andaaz_se.server import app

    client = TestClient(app)
    home = client.get("/")
    assert home.status_code == 200
    assert "Andaaz Se" in home.text

    boot = client.get("/api/bootstrap")
    assert boot.status_code == 200
    payload = boot.json()
    assert len(payload["episodes"]) >= 1
    assert payload["recipe"]["preview_gif_url"].endswith(".gif")
    assert len(payload["recipe"]["ingredients"]) >= 3

    demo = client.post("/api/run-demo", json={"episode_id": "ep_val_01"})
    assert demo.status_code == 200
    demo_data = demo.json()
    assert demo_data["episode_id"] == "ep_val_01"
    assert demo_data["inference_ms"] > 0

    # Video upload without transcript should succeed in visual-only mode (no 500)
    with open("benchmark_data/val/ep_val_00.mp4", "rb") as vf:
        up = client.post("/api/analyze", files={"video": ("clip.mp4", vf, "video/mp4")})
    assert up.status_code == 200
    up_data = up.json()
    assert up_data["analysis_mode"] == "visual_only_no_asr"
    assert len(up_data["steps"]) >= 1

    # Invalid transcript file should return 400 with clear detail (not 500)
    with open("benchmark_data/val/ep_val_00.mp4", "rb") as vf:
        bad = client.post(
            "/api/analyze",
            files={
                "video": ("clip.mp4", vf, "video/mp4"),
                "transcript": ("bad.json", b"\xff\xfeinvalid", "application/json"),
            },
        )
    assert bad.status_code == 400
    assert "detail" in bad.json()
