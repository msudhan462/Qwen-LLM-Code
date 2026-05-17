"""
Decoder Layer — Single Transformer Block
==========================================
One repeating unit in Qwen3. The model stacks 94 of these.

Architecture (Pre-Norm):
  x = x + GQA(RMSNorm1(x))           ← attention sub-block
  x = x + MoELayer(RMSNorm2(x))      ← feed-forward sub-block

Pre-Norm: normalize BEFORE the sub-block so gradients flow cleanly
through the residual skip connection during backprop.

Qwen3-235B config:
  num_hidden_layers = 94
  hidden_size       = 7168
  rms_norm_eps      = 1e-5
"""

import torch
from torch import nn

from config import Qwen3Config
from rmsnorm import RMSNorm
from gqa import GroupedQueryAttention
from moe_layer import MoELayer


class DecoderLayer(nn.Module):
    """
    One Qwen3 decoder layer: attention + MoE feed-forward with pre-norm and residuals.

    Args:
        config (Qwen3Config): Model configuration — all hyperparameters in one object.
    """

    def __init__(self, config: Qwen3Config):
        super().__init__()

        # Two separate RMSNorms — each learns independent scale for its sub-block.
        # input_layernorm normalizes before attention.
        # post_attention_layernorm normalizes before MoE (after attention residual add).
        self.input_layernorm          = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.self_attn = GroupedQueryAttention(config)
        self.mlp       = MoELayer(config)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x:               (batch, seq_len, hidden_size)
            attention_mask:  Optional causal/padding mask for attention.

        Returns:
            x:        (batch, seq_len, hidden_size) — updated hidden states
            aux_loss: scalar — MoE load balancing loss for this layer
        """

        # ── Attention sub-block ───────────────────────────────────────────────
        # Pre-norm: normalize x first, pass normalized version to attention.
        # Residual: add original x back — attention output is a correction, not a replacement.
        residual = x
        x = self.input_layernorm(x)
        x = self.self_attn(x, attention_mask=attention_mask)
        x = residual + x   # residual add — gradient highway through skip connection

        # ── MoE sub-block ────────────────────────────────────────────────────
        # Same pattern: pre-norm → transform → residual add.
        # MoE also returns aux_loss which must be propagated to the model level.
        residual = x
        x = self.post_attention_layernorm(x)
        x, aux_loss = self.mlp(x)
        x = residual + x

        return x, aux_loss
