"""
Qwen3MoE — Full Base Model
============================
Stacks all blocks into the complete transformer model (without LM head).

Architecture:
  token_ids → Embedding → 94 × DecoderLayer → RMSNorm → hidden_states

The LM head (hidden_states → logits) lives in Qwen3MoEForCausalLM.
Separating the base model allows reuse for non-generation tasks
(e.g. embedding extraction, classification).

Qwen3-235B config:
  vocab_size            = 151936
  hidden_size           = 7168
  num_hidden_layers     = 94
  num_attention_heads   = 64
  num_key_value_heads   = 4
  moe_intermediate_size = 1536
  num_experts           = 128
  num_experts_per_tok   = 8
  rope_theta            = 1_000_000
  max_position_embeddings = 32768
  rms_norm_eps          = 1e-5
"""

import torch
from torch import nn

from config import Qwen3Config
from rmsnorm import RMSNorm
from decoder_layer import DecoderLayer


class Qwen3MoE(nn.Module):
    """
    Qwen3 MoE base model — embedding + transformer layers + final norm.

    Does not include the LM head. Returns hidden states and the summed
    auxiliary load balancing loss across all layers.

    Args:
        config (Qwen3Config): Model configuration — all hyperparameters in one object.
    """

    def __init__(self, config: Qwen3Config):
        super().__init__()

        # Token embedding — maps integer token IDs to dense vectors.
        # No positional embedding table: RoPE handles position inside each attention layer.
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

        # 94 decoder layers, each identical in architecture.
        # nn.ModuleList registers all layers so parameters are tracked and
        # device placement works with .to(device).
        self.layers = nn.ModuleList([
            DecoderLayer(config)
            for _ in range(config.num_hidden_layers)
        ])

        # Final RMSNorm applied after all decoder layers, before the LM head.
        # Standardizes scale of hidden states for the linear projection that follows.
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            input_ids:      (batch, seq_len)  — integer token IDs
            attention_mask: Optional mask for padding. Shape: (batch, 1, seq_len, seq_len)

        Returns:
            hidden_states: (batch, seq_len, hidden_size) — final representations
            aux_loss:      scalar — sum of MoE load balancing losses across all layers
        """

        # ── Token embedding ───────────────────────────────────────────────────
        # Look up embedding vector for each token ID.
        # (batch, seq_len) → (batch, seq_len, hidden_size)
        hidden_states = self.embed_tokens(input_ids)

        # ── Decoder layers ────────────────────────────────────────────────────
        # Accumulate auxiliary loss from all 94 MoE layers.
        # Each layer adds its load balancing loss — sum for the final training signal.
        total_aux_loss = torch.tensor(0.0, device=hidden_states.device)

        for layer in self.layers:
            hidden_states, aux_loss = layer(hidden_states, attention_mask=attention_mask)
            total_aux_loss = total_aux_loss + aux_loss

        # ── Final normalization ───────────────────────────────────────────────
        # Normalize before handing hidden states to the LM head.
        hidden_states = self.norm(hidden_states)

        return hidden_states, total_aux_loss
