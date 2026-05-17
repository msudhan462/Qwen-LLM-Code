"""
MoE Layer — Mixture of Experts Feed-Forward Block
===================================================
Replaces the dense MLP in each transformer block.

Architecture:
  output = SharedExpert(x) + Σ_i (weight_i × Expert_i(x))
                                   i ∈ top-k selected by router

Components:
  - 1 shared expert  → always processes every token (no routing)
  - 128 routed experts → only top-8 active per token
  - MoERouter → produces routing weights and expert indices

Qwen3-235B config:
  hidden_size           = 7168
  moe_intermediate_size = 1536   (each expert)
  num_experts           = 128
  num_experts_per_tok   = 8
  num_shared_experts    = 1
"""

import torch
from torch import nn

from config import Qwen3Config
from mlp import MLP
from moe_router import MoERouter


class MoELayer(nn.Module):
    """
    Sparse Mixture of Experts layer for Qwen3.

    Each token is processed by:
      - 1 shared expert (always)
      - top-k routed experts (selected by router)

    Args:
        config (Qwen3Config): Model configuration — all hyperparameters in one object.
    """

    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k       = config.num_experts_per_tok

        # Router decides which experts each token goes to.
        self.router = MoERouter(config)

        # 128 routed experts — each a separate MLP with the same architecture.
        # nn.ModuleList registers all experts as proper submodules
        # so their parameters appear in model.parameters() and move with .to(device).
        self.experts = nn.ModuleList([
            MLP(hidden_size=config.hidden_size, intermediate_size=config.moe_intermediate_size)
            for _ in range(config.num_experts)
        ])

        # 1 shared expert — always processes every token.
        # Not subject to routing or load balancing.
        self.shared_expert = MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, hidden_size)

        Returns:
            output:   (batch, seq_len, hidden_size)
            aux_loss: scalar — load balancing loss, add to training loss
        """
        batch, seq_len, hidden_size = x.shape

        # ── Shared expert (always active) ─────────────────────────────────────
        # Runs on all tokens before any routing. Output will be added at the end.
        shared_out = self.shared_expert(x)   # (batch, seq, hidden_size)

        # ── Router ────────────────────────────────────────────────────────────
        # routing_weights:  (batch, seq, top_k)  — normalized, sum to 1 per token
        # selected_experts: (batch, seq, top_k)  — expert indices, int64
        # aux_loss:          scalar
        routing_weights, selected_experts, aux_loss = self.router(x)

        # ── Token dispatch ────────────────────────────────────────────────────
        # Flatten tokens for easier expert grouping.
        # (batch, seq, hidden) → (num_tokens, hidden)
        num_tokens = batch * seq_len
        x_flat = x.view(num_tokens, hidden_size)

        # Accumulator for routed expert outputs.
        # Each token collects weighted contributions from its top-k experts.
        routed_out = torch.zeros_like(x_flat)   # (num_tokens, hidden_size)

        # Flatten routing info to match x_flat.
        # (batch, seq, top_k) → (num_tokens, top_k)
        flat_weights = routing_weights.view(num_tokens, self.top_k)
        flat_indices = selected_experts.view(num_tokens, self.top_k)

        # Process each expert independently.
        # For each expert, gather only the tokens assigned to it, run the MLP,
        # then scatter the weighted result back to the correct token positions.
        #
        # Why loop over experts rather than tokens?
        #   Looping over 128 experts keeps each expert's batch large enough
        #   for efficient GPU matmuls. Looping over tokens would create 128
        #   separate single-token forward passes — extremely slow.
        for expert_idx in range(self.num_experts):
            expert = self.experts[expert_idx]

            # Find which (token, slot) pairs selected this expert.
            # flat_indices shape: (num_tokens, top_k)
            # token_mask shape:   (num_tokens, top_k) — True where expert_idx selected
            token_mask = flat_indices == expert_idx   # (num_tokens, top_k)

            # token_ids: which tokens selected this expert (may appear multiple times
            # if the same expert is picked in different top-k slots — rare but possible)
            token_ids, slot_ids = token_mask.nonzero(as_tuple=True)

            if token_ids.numel() == 0:
                # No tokens selected this expert — skip entirely.
                continue

            # Gather the tokens assigned to this expert.
            expert_input = x_flat[token_ids]   # (assigned_tokens, hidden_size)

            # Run expert MLP.
            expert_output = expert(expert_input)   # (assigned_tokens, hidden_size)

            # Retrieve the routing weight for each (token, slot) pair.
            weights = flat_weights[token_ids, slot_ids].unsqueeze(-1)   # (assigned_tokens, 1)

            # Scatter weighted output back to the token accumulator.
            # index_add_ adds to routed_out[token_ids] += weights * expert_output
            routed_out.index_add_(0, token_ids, weights * expert_output)

        # Reshape routed output back to (batch, seq, hidden_size).
        routed_out = routed_out.view(batch, seq_len, hidden_size)

        # ── Combine shared and routed outputs ─────────────────────────────────
        # Addition (not concatenation) — both contribute to the same hidden space.
        output = shared_out + routed_out

        return output, aux_loss
