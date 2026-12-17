"""Multi-task loss functions for temporal alignment, quantity calibration, and state prediction."""

from typing import Dict, Tuple

import torch
import torch.nn.functional as F


def compute_multitask_loss(
    outputs: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute weighted multi-task loss across alignment, action, quantity, volume, and state."""
    is_live = batch["is_live"].float()  # [B]
    has_qty = batch["has_quantity"].float()  # [B]

    # 1. Live action vs retrospective chatter
    loss_live = F.binary_cross_entropy_with_logits(outputs["live_action_logit"], is_live)

    # 2. Temporal alignment KL divergence (only on live action items)
    log_align_probs = F.log_softmax(outputs["align_logits"], dim=-1)
    kl_per_item = F.kl_div(log_align_probs, batch["align_target"], reduction="none").sum(dim=-1)
    live_denom = is_live.sum().clamp(min=1.0)
    loss_align = (kl_per_item * is_live).sum() / live_denom

    # 3. Action classification
    loss_action = F.cross_entropy(outputs["action_logits"], batch["action_label"])

    # 4. Quantity bucket classification (masked to ingredient-addition events)
    qty_ce = F.cross_entropy(outputs["quantity_logits"], batch["quantity_label"], reduction="none")
    qty_denom = has_qty.sum().clamp(min=1.0)
    loss_qty = (qty_ce * has_qty).sum() / qty_denom

    # 5. Heteroscedastic log-ml regression (Gaussian NLL)
    mu = outputs["vol_mean_log_ml"]
    sigma = outputs["vol_std_log_ml"]
    target_log_ml = batch["volume_log_ml"]
    nll = 0.5 * ((target_log_ml - mu) / sigma) ** 2 + torch.log(sigma)
    loss_vol = (nll * has_qty).sum() / qty_denom

    # 6. Frame-level pan cooking state supervision
    b, t, c = outputs["frame_state_logits"].shape
    loss_state = F.cross_entropy(
        outputs["frame_state_logits"].reshape(b * t, c),
        batch["frame_state_labels"].reshape(b * t),
    )

    total_loss = (
        1.2 * loss_live
        + 2.0 * loss_align
        + 1.0 * loss_action
        + 1.5 * loss_qty
        + 0.8 * loss_vol
        + 1.2 * loss_state
    )

    metrics = {
        "total": float(total_loss.detach().cpu()),
        "live": float(loss_live.detach().cpu()),
        "align": float(loss_align.detach().cpu()),
        "action": float(loss_action.detach().cpu()),
        "qty": float(loss_qty.detach().cpu()),
        "vol": float(loss_vol.detach().cpu()),
        "state": float(loss_state.detach().cpu()),
    }
    return total_loss, metrics
