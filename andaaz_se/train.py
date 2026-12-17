"""Training & held-out evaluation script for AndaazMultimodalModel."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from andaaz_se.config import AndaazConfig
from andaaz_se.data.dataset import AndaazWindowDataset
from andaaz_se.data.synthetic_kitchen import generate_benchmark_suite
from andaaz_se.losses import compute_multitask_loss
from andaaz_se.model import AndaazMultimodalModel


@torch.no_grad()
def evaluate_model(
    model: AndaazMultimodalModel,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate alignment offset MAE, naive baseline comparison, quantity & state accuracy."""
    model.eval()
    offset_errors: List[float] = []
    naive_errors: List[float] = []
    within_1s = []
    naive_within_1s = []
    live_correct = 0
    live_total = 0
    action_correct = 0
    action_total = 0
    qty_correct = 0
    qty_top2_correct = 0
    qty_total = 0
    vol_abs_errs: List[float] = []
    state_correct = 0
    state_total = 0

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(batch["video_seq"], batch["token_ids"], batch["lexical_prior"])

        # Live vs retrospective
        pred_live = (torch.sigmoid(out["live_action_logit"]) >= 0.5).long()
        live_correct += int((pred_live == batch["is_live"]).sum().item())
        live_total += batch["is_live"].numel()

        # Action accuracy
        pred_action = out["action_logits"].argmax(dim=-1)
        action_correct += int((pred_action == batch["action_label"]).sum().item())
        action_total += batch["action_label"].numel()

        # Temporal alignment error vs naive transcript anchor baseline
        live_mask = batch["is_live"] == 1
        if live_mask.any():
            pred_idx = out["align_probs"][live_mask].argmax(dim=-1)
            win_times = batch["win_times"][live_mask]
            pred_t = win_times.gather(1, pred_idx.unsqueeze(1)).squeeze(1)
            true_t = batch["true_mid_s"][live_mask]
            anchor_t = batch["anchor_s"][live_mask]

            model_err = torch.abs(pred_t - true_t)
            base_err = torch.abs(anchor_t - true_t)
            offset_errors.extend(model_err.cpu().tolist())
            naive_errors.extend(base_err.cpu().tolist())
            within_1s.extend((model_err <= 1.0).float().cpu().tolist())
            naive_within_1s.extend((base_err <= 1.0).float().cpu().tolist())

        # Quantity bucket & ml error
        qty_mask = batch["has_quantity"] == 1
        if qty_mask.any():
            q_logits = out["quantity_logits"][qty_mask]
            q_true = batch["quantity_label"][qty_mask]
            q_pred = q_logits.argmax(dim=-1)
            q_top2 = q_logits.topk(2, dim=-1).indices
            qty_correct += int((q_pred == q_true).sum().item())
            qty_top2_correct += int((q_top2 == q_true.unsqueeze(1)).any(dim=-1).sum().item())
            qty_total += int(q_true.numel())

            pred_ml = torch.exp(out["vol_mean_log_ml"][qty_mask])
            true_ml = torch.exp(batch["volume_log_ml"][qty_mask])
            vol_abs_errs.extend(torch.abs(pred_ml - true_ml).cpu().tolist())

        # Cooking state frame accuracy
        pred_state = out["frame_state_logits"].argmax(dim=-1)
        state_correct += int((pred_state == batch["frame_state_labels"]).sum().item())
        state_total += batch["frame_state_labels"].numel()

    return {
        "alignment_mae_sec": float(np.mean(offset_errors)) if offset_errors else 0.0,
        "naive_anchor_mae_sec": float(np.mean(naive_errors)) if naive_errors else 0.0,
        "alignment_within_1s_acc": float(np.mean(within_1s)) if within_1s else 0.0,
        "naive_within_1s_acc": float(np.mean(naive_within_1s)) if naive_within_1s else 0.0,
        "live_vs_chatter_acc": live_correct / max(1, live_total),
        "action_acc": action_correct / max(1, action_total),
        "quantity_top1_acc": qty_correct / max(1, qty_total),
        "quantity_top2_acc": qty_top2_correct / max(1, qty_total),
        "volume_mae_ml": float(np.mean(vol_abs_errs)) if vol_abs_errs else 0.0,
        "cooking_state_acc": state_correct / max(1, state_total),
    }


def train_and_save(
    data_dir: str = "benchmark_data",
    checkpoint_path: str = "checkpoints/andaaz_model.pt",
    num_train: int = 18,
    num_val: int = 6,
    epochs: int = 35,
) -> Dict[str, Any]:
    """Generate/load benchmark data, train AndaazMultimodalModel, evaluate, and save checkpoint."""
    cfg = AndaazConfig(epochs=epochs, checkpoint_path=checkpoint_path)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    manifest_path = Path(data_dir) / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = generate_benchmark_suite(data_dir, num_train=num_train, num_val=num_val, base_seed=cfg.seed)

    train_ds = AndaazWindowDataset(manifest["train"], cfg)
    val_ds = AndaazWindowDataset(manifest["val"], cfg)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

    device = torch.device("cpu")
    model = AndaazMultimodalModel(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    best_score = -1.0
    best_metrics: Dict[str, float] = {}
    ckpt_out = Path(checkpoint_path)
    ckpt_out.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        epoch_losses: List[float] = []
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            out = model(batch["video_seq"], batch["token_ids"], batch["lexical_prior"])
            loss, _ = compute_multitask_loss(out, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))
        scheduler.step()

        val_metrics = evaluate_model(model, val_loader, device)
        composite = (
            0.35 * val_metrics["alignment_within_1s_acc"]
            + 0.30 * val_metrics["quantity_top1_acc"]
            + 0.20 * val_metrics["cooking_state_acc"]
            + 0.15 * val_metrics["live_vs_chatter_acc"]
        )
        if composite >= best_score:
            best_score = composite
            best_metrics = val_metrics
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": asdict(cfg),
                    "val_metrics": val_metrics,
                    "epoch": epoch,
                },
                ckpt_out,
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == cfg.epochs:
            print(
                f"Epoch {epoch:02d}/{cfg.epochs:02d} | loss={np.mean(epoch_losses):.3f} | "
                f"align@1s={val_metrics['alignment_within_1s_acc']:.2f} "
                f"(naive={val_metrics['naive_within_1s_acc']:.2f}) | "
                f"qty_top1={val_metrics['quantity_top1_acc']:.2f} | "
                f"state_acc={val_metrics['cooking_state_acc']:.2f}"
            )

    eval_path = ckpt_out.parent / "eval_report.json"
    report = {
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "best_val_metrics": best_metrics,
        "checkpoint": str(ckpt_out),
    }
    eval_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Andaaz Se Multimodal Alignment Model")
    parser.add_argument("--data-dir", default="benchmark_data")
    parser.add_argument("--checkpoint", default="checkpoints/andaaz_model.pt")
    parser.add_argument("--num-train", type=int, default=18)
    parser.add_argument("--num-val", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=35)
    args = parser.parse_args()

    report = train_and_save(
        data_dir=args.data_dir,
        checkpoint_path=args.checkpoint,
        num_train=args.num_train,
        num_val=args.num_val,
        epochs=args.epochs,
    )
    print("\nTraining complete. Best validation metrics:")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
