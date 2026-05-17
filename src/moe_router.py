"""
MoE Router — Sparse Top-k Gating
==================================
Decides which experts each token is sent to.

Algorithm:
  1. Linear projection: hidden_size → num_experts  (router gate)
  2. Softmax over all experts → routing probabilities
  3. Top-k selection → pick 8 highest-scoring experts per token
  4. Renormalize selected scores → routing weights (sum to 1 per token)
  5. Compute auxiliary load balancing loss during training

Qwen3-235B config:
  hidden_size           = 7168
  num_experts           = 128
  num_experts_per_tok   = 8
  router_aux_loss_coef  = 0.001
"""

import torch
import torch.nn.functional as F
from torch import nn

from config import Qwen3Config


class MoERouter(nn.Module):
    """
    Sparse top-k router for Mixture of Experts.

    Produces per-token routing weights and expert indices, plus an auxiliary
    load balancing loss to prevent expert collapse during training.

    Args:
        config (Qwen3Config): Model configuration — all hyperparameters in one object.
    """

    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.num_experts  = config.num_experts
        self.top_k        = config.num_experts_per_tok
        self.aux_loss_coef = config.router_aux_loss_coef

        # Linear gate: hidden_size → num_experts.
        # No bias — bias can create a persistent score offset that biases routing
        # toward certain experts regardless of input content.
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, hidden_size)  — one vector per token

        Returns:
            routing_weights: (batch, seq_len, top_k)  — normalized scores, sum to 1 per token
            selected_experts:(batch, seq_len, top_k)  — expert indices (int64)
            aux_loss:        scalar tensor             — load balancing loss (add to training loss)
        """
        # Step 1 — Compute routing logits.
        # Shape: (batch, seq, num_experts)
        logits = self.gate(x)

        # Step 2 — Softmax over all experts to get routing probabilities.
        # Softmax is computed in float32 for numerical stability — logits can be
        # in bfloat16, but softmax over 128 values risks precision loss there.
        scores = F.softmax(logits.float(), dim=-1).to(x.dtype)
        # Shape: (batch, seq, num_experts)  — sums to 1 per token across experts

        # Step 3 — Select top-k experts per token.
        # topk returns values (scores) and indices (expert ids) of the k largest.
        # dim=-1 → top-k over the expert dimension, independently per token.
        top_scores, selected_experts = torch.topk(scores, self.top_k, dim=-1)
        # top_scores:       (batch, seq, top_k)
        # selected_experts: (batch, seq, top_k)

        # Step 4 — Renormalize selected scores so they sum to 1 per token.
        # Without renorm, the 8 weights would sum to less than 1 (the other
        # 120 experts' probability mass is discarded). Renorm recovers scale.
        routing_weights = top_scores / top_scores.sum(dim=-1, keepdim=True)
        # Shape: (batch, seq, top_k)

        # Step 5 — Auxiliary load balancing loss (only meaningful during training).
        # Prevents expert collapse: without this loss the router sends all tokens
        # to a few popular experts and ignores the rest.
        aux_loss = self._load_balance_loss(scores)

        return routing_weights, selected_experts, aux_loss

    def _load_balance_loss(self, scores: torch.Tensor) -> torch.Tensor:
        """
        Computes auxiliary load balancing loss.

        L_aux = alpha * num_experts * sum_i(f_i * P_i)

        f_i = fraction of tokens actually routed to expert i  (hard, based on top-k mask)
        P_i = average routing probability for expert i        (soft, differentiable)

        f_i * P_i is minimized when load is perfectly uniform across experts.

        Args:
            scores: (batch, seq, num_experts) — softmax probabilities

        Returns:
            Scalar loss tensor.
        """
        # Flatten batch and seq into a single token dimension for easier computation.
        # (batch, seq, num_experts) → (num_tokens, num_experts)
        num_tokens = scores.shape[0] * scores.shape[1]
        scores_flat = scores.view(num_tokens, self.num_experts)

        # f_i — fraction of tokens that selected expert i in their top-k.
        # Build a one-hot mask over top-k selections, then average over tokens.
        with torch.no_grad():
            # top-k indices, shape: (num_tokens, top_k)
            topk_indices = torch.topk(scores_flat, self.top_k, dim=-1).indices

            # One-hot encode which experts were selected per token.
            # Shape: (num_tokens, num_experts)
            mask = torch.zeros_like(scores_flat)
            mask.scatter_(1, topk_indices, 1.0)

        # Average mask over tokens → fraction of tokens per expert.
        # Shape: (num_experts,)
        f = mask.mean(dim=0)

        # P_i — average routing probability for expert i.
        # Shape: (num_experts,)
        P = scores_flat.mean(dim=0)

        # Dot product sums f_i * P_i across all experts.
        # Scale by num_experts so the loss magnitude is independent of expert count.
        aux_loss = self.aux_loss_coef * self.num_experts * (f * P).sum()

        return aux_loss
