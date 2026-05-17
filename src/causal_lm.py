"""
Qwen3MoEForCausalLM — Full Language Model
===========================================
Base model + LM head for next-token prediction.

Architecture:
  input_ids → Qwen3MoE → hidden_states → LM Head → logits

LM head weight is tied to the embedding table — they share the same
parameters, saving 1.1B weights and improving consistency between
input representations and output predictions.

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
import torch.nn.functional as F
from torch import nn
from dataclasses import dataclass

from config import Qwen3Config
from model import Qwen3MoE


@dataclass
class CausalLMOutput:
    """Structured output from the model forward pass."""
    logits: torch.Tensor       # (batch, seq_len, vocab_size)
    loss: torch.Tensor | None  # scalar training loss, None at inference
    aux_loss: torch.Tensor     # scalar MoE load balancing loss


class Qwen3MoEForCausalLM(nn.Module):
    """
    Qwen3 MoE model with a causal language modeling head.

    Wraps Qwen3MoE (base model) and adds:
      - LM head: linear projection hidden_size → vocab_size
      - Weight tying: LM head shares weights with the token embedding table
      - Loss computation: cross-entropy + auxiliary load balancing loss

    Args:
        config (Qwen3Config): Model configuration — all hyperparameters in one object.
    """

    def __init__(self, config: Qwen3Config):
        super().__init__()

        self.model = Qwen3MoE(config)

        # LM head: projects hidden states to vocabulary logits.
        # bias=False — bias would add a persistent per-token prior, not useful here.
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Weight tying: share parameters between embedding table and LM head.
        # The embedding maps token_id → vector; the LM head maps vector → token scores.
        # Both represent the same token vocabulary — tying enforces consistency.
        # After tying, lm_head.weight IS embed_tokens.weight — same tensor object.
        self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> CausalLMOutput:
        """
        Args:
            input_ids:      (batch, seq_len)    — integer token IDs
            attention_mask: Optional mask.       Shape: (batch, 1, seq_len, seq_len)
            labels:         (batch, seq_len)    — target token IDs for training.
                            Use -100 at positions to ignore in loss computation.
                            If None, loss is not computed (inference mode).

        Returns:
            CausalLMOutput with logits, loss (or None), and aux_loss.
        """

        # ── Base model ────────────────────────────────────────────────────────
        hidden_states, aux_loss = self.model(input_ids, attention_mask=attention_mask)
        # hidden_states: (batch, seq_len, hidden_size)

        # ── LM head ───────────────────────────────────────────────────────────
        # Project to vocabulary — one score per token per position.
        # Computed in float32 for numerical stability regardless of model dtype,
        # since softmax/cross-entropy over 151936 classes is precision-sensitive.
        logits = self.lm_head(hidden_states.float())
        # logits: (batch, seq_len, vocab_size)

        # ── Loss computation (training only) ──────────────────────────────────
        loss = None
        if labels is not None:
            # Causal LM shift: logits at position i predict the token at position i+1.
            # Drop the last logit (no target after the last token).
            # Drop the first label (no logit predicts the first token from nothing).
            shift_logits = logits[:, :-1, :].contiguous()   # (B, S-1, vocab_size)
            shift_labels = labels[:, 1:].contiguous()        # (B, S-1)

            # Flatten batch and sequence into one dimension for F.cross_entropy.
            # F.cross_entropy expects (N, C) logits and (N,) labels.
            # ignore_index=-100 skips padding tokens — no gradient flows from them.
            ce_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

            # Add auxiliary load balancing loss from all MoE layers.
            # aux_loss is already weighted by aux_loss_coef inside MoERouter.
            loss = ce_loss + aux_loss

        return CausalLMOutput(logits=logits, loss=loss, aux_loss=aux_loss)

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_p: float = 1.0,
    ) -> torch.Tensor:
        """
        Simple autoregressive generation loop.

        Args:
            input_ids:      (batch, prompt_len) — prompt token IDs
            max_new_tokens: Number of new tokens to generate.
            temperature:    Softmax temperature. 1.0 = no change, <1.0 = sharper.
            top_p:          Nucleus sampling threshold. 1.0 = disabled.

        Returns:
            (batch, prompt_len + max_new_tokens) — full sequence including prompt.
        """
        for _ in range(max_new_tokens):
            output = self.forward(input_ids)
            # Take logits at the last position — this predicts the next token.
            next_logits = output.logits[:, -1, :]   # (batch, vocab_size)

            # Temperature scaling — lower temperature = more confident/deterministic.
            next_logits = next_logits / temperature

            # Top-p (nucleus) sampling — keep only tokens in top-p probability mass.
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                # Remove tokens with cumulative probability above top_p threshold.
                sorted_indices_to_remove = cumulative_probs - F.softmax(sorted_logits, dim=-1) > top_p
                sorted_logits[sorted_indices_to_remove] = float('-inf')
                # Scatter modified logits back to original ordering.
                next_logits = torch.scatter(next_logits, 1, sorted_indices, sorted_logits)

            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)   # (batch, 1)

            input_ids = torch.cat([input_ids, next_token], dim=1)

        return input_ids
