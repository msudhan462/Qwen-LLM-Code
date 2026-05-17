"""
MLP — SwiGLU Feed-Forward Network
===================================
Paper: "GLU Variants Improve Transformer" (Noam Shazeer, 2020)
       https://arxiv.org/abs/2002.05202

SwiGLU formula:
  gate   = gate_proj(x)           shape: (batch, seq, intermediate_size)
  up     = up_proj(x)             shape: (batch, seq, intermediate_size)
  hidden = SiLU(gate) * up        element-wise — gate controls feature flow
  output = down_proj(hidden)      shape: (batch, seq, hidden_size)

Qwen3-235B expert config:
  hidden_size           = 7168
  moe_intermediate_size = 1536   (per expert inside MoE layer)
  bias                  = False
"""

import torch
import torch.nn.functional as F
from torch import nn


class MLP(nn.Module):
    """
    SwiGLU Feed-Forward Network used as each expert inside the MoE layer.

    Two parallel projections (gate + up) followed by element-wise gating,
    then a single down projection back to hidden_size.

    Args:
        hidden_size (int):       Input and output dimension. e.g. 7168
        intermediate_size (int): Inner dimension. e.g. 1536 per expert in Qwen3
    """

    def __init__(self, hidden_size: int = 7168, intermediate_size: int = 1536):
        super().__init__()

        # gate_proj and up_proj are computed in parallel from the same input x.
        # They have identical shapes — gate learns what to pass, up holds values.
        # bias=False — Qwen3 drops bias from all FFN projections.
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj   = nn.Linear(hidden_size, intermediate_size, bias=False)

        # down_proj projects the gated intermediate back to hidden_size.
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, hidden_size)  or  (num_tokens, hidden_size)
               Works for any prefix shape — MLP operates on the last dim only.

        Returns:
            Same shape as input.
        """
        # gate and up are computed from the same x in parallel.
        # In practice a single fused kernel can compute both at once.
        gate = self.gate_proj(x)   # (..., intermediate_size)
        up   = self.up_proj(x)     # (..., intermediate_size)

        # SiLU(gate) acts as a soft gate — values near 0 suppress features,
        # large positive values amplify them, large negative values negate them.
        # Element-wise multiply with up: gate decides how much of each feature passes.
        # F.silu is fused in PyTorch — more efficient than x * torch.sigmoid(x) manually.
        hidden = F.silu(gate) * up   # (..., intermediate_size)

        # Project back to hidden_size.
        return self.down_proj(hidden)   # (..., hidden_size)
