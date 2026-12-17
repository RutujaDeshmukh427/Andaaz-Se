"""Cross-modal speech-to-action alignment, quantity calibration, and cooking state model."""

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from andaaz_se.config import ACTION_TYPES, COOKING_STATES, QUANTITY_BUCKETS, AndaazConfig


class AndaazMultimodalModel(nn.Module):
    """Multi-task PyTorch model for asynchronous speech-to-action alignment & quantification.

    Given a spoken cue embedding and a surrounding video window [t-4.5s, t+4.5s]:
      1. Localizes the exact physical action window via cross-modal temporal attention.
      2. Filters out retrospective chatter vs live pan actions.
      3. Classifies action type + calibrated discrete quantity bucket + continuous ml estimate.
      4. Classifies culinary pan state (e.g., ready_for_milk_glossy vs moisture_release).
    """

    def __init__(self, cfg: AndaazConfig):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden_dim

        # Visual temporal encoder
        self.vis_proj = nn.Sequential(
            nn.Linear(cfg.video_feature_dim, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.pos_embed = nn.Parameter(torch.randn(1, cfg.alignment_steps, h) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=h,
            nhead=cfg.num_heads,
            dim_feedforward=h * 2,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
        )
        self.vis_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)

        # Text + lexical prior encoder
        self.token_emb = nn.Embedding(cfg.text_vocab_size, cfg.text_embed_dim, padding_idx=0)
        self.prior_proj = nn.Sequential(
            nn.Linear(12, cfg.text_embed_dim),
            nn.GELU(),
        )
        self.text_fuse = nn.Sequential(
            nn.Linear(cfg.text_embed_dim * 2, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )

        # Cross-modal temporal alignment attention projections
        self.align_q = nn.Linear(h, h)
        self.align_k = nn.Linear(h, h)
        self.align_motion_bias = nn.Linear(h, 1)

        # Joint multimodal fusion MLP
        self.joint_mlp = nn.Sequential(
            nn.Linear(h * 3, h * 2),
            nn.LayerNorm(h * 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(h * 2, h),
            nn.GELU(),
        )

        # Multi-task prediction heads
        self.live_action_head = nn.Linear(h, 1)
        self.action_head = nn.Linear(h, len(ACTION_TYPES))
        self.quantity_head = nn.Linear(h, len(QUANTITY_BUCKETS))
        self.volume_head = nn.Linear(h, 2)  # [mean_log_ml, raw_log_std]

        # Pan visual state head (can run directly on single/pooled visual frames)
        self.state_head = nn.Sequential(
            nn.Linear(h, h // 2),
            nn.GELU(),
            nn.Linear(h // 2, len(COOKING_STATES)),
        )

    def encode_video(self, video_seq: torch.Tensor) -> torch.Tensor:
        """Encode [B, T, F] video window into contextualized [B, T, H] representations."""
        x = self.vis_proj(video_seq)
        t_len = x.size(1)
        if t_len <= self.pos_embed.size(1):
            x = x + self.pos_embed[:, :t_len, :]
        else:
            pos = F.interpolate(
                self.pos_embed.transpose(1, 2), size=t_len, mode="linear", align_corners=False
            ).transpose(1, 2)
            x = x + pos
        return self.vis_encoder(x)

    def encode_text(self, token_ids: torch.Tensor, lexical_prior: torch.Tensor) -> torch.Tensor:
        """Encode [B, L] token indices and [B, 12] domain priors into [B, H]."""
        mask = (token_ids != 0).unsqueeze(-1).float()
        emb = self.token_emb(token_ids) * mask
        denom = mask.sum(dim=1).clamp(min=1.0)
        mean_emb = emb.sum(dim=1) / denom
        prior_emb = self.prior_proj(lexical_prior)
        return self.text_fuse(torch.cat([mean_emb, prior_emb], dim=-1))

    def forward(
        self,
        video_seq: torch.Tensor,
        token_ids: torch.Tensor,
        lexical_prior: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        v_enc = self.encode_video(video_seq)  # [B, T, H]
        q_txt = self.encode_text(token_ids, lexical_prior)  # [B, H]

        # Cross-modal temporal attention over all T candidate frame slots
        q = self.align_q(q_txt).unsqueeze(1)  # [B, 1, H]
        k = self.align_k(v_enc)  # [B, T, H]
        scale = float(q.size(-1)) ** 0.5
        sim = torch.bmm(q, k.transpose(1, 2)).squeeze(1) / scale  # [B, T]
        motion_salience = self.align_motion_bias(v_enc).squeeze(-1)  # [B, T]
        align_logits = sim + 0.5 * motion_salience  # [B, T]
        align_probs = F.softmax(align_logits, dim=-1)  # [B, T]

        # Soft-aligned visual feature + pre/post state contrast around aligned peak
        v_aligned = torch.bmm(align_probs.unsqueeze(1), v_enc).squeeze(1)  # [B, H]
        center_idx = v_enc.size(1) // 2
        v_before = v_enc[:, : max(1, center_idx // 2), :].mean(dim=1)
        v_after = v_enc[:, min(v_enc.size(1) - 1, center_idx + 2) :, :].mean(dim=1)
        v_delta = v_after - v_before

        joint = self.joint_mlp(torch.cat([v_aligned, v_delta, q_txt], dim=-1))  # [B, H]

        vol_out = self.volume_head(joint)
        vol_mean_log_ml = vol_out[:, 0]
        vol_log_std = F.softplus(vol_out[:, 1]) + 0.08

        return {
            "align_logits": align_logits,
            "align_probs": align_probs,
            "live_action_logit": self.live_action_head(joint).squeeze(-1),
            "action_logits": self.action_head(joint),
            "quantity_logits": self.quantity_head(joint),
            "vol_mean_log_ml": vol_mean_log_ml,
            "vol_std_log_ml": vol_log_std,
            "state_logits": self.state_head(v_aligned),
            "frame_state_logits": self.state_head(v_enc),  # [B, T, num_states]
        }

    @torch.no_grad()
    def predict_timeline_states(self, full_video_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Classify cooking state for every sampled frame in a full video [T_full, 24]."""
        self.eval()
        x = self.vis_proj(full_video_features.unsqueeze(0))  # [1, T_full, H]
        # Sliding chunk encoding if longer than training window
        t_full = x.size(1)
        if t_full <= self.pos_embed.size(1):
            enc = self.vis_encoder(x + self.pos_embed[:, :t_full, :])
        else:
            enc = self.vis_encoder(x)
        logits = self.state_head(enc).squeeze(0)  # [T_full, num_states]
        probs = F.softmax(logits, dim=-1)
        return probs, logits.argmax(dim=-1)
