"""
RMSNorm — Root Mean Square Layer Normalization
===============================================
Paper: "Root Mean Square Layer Normalization" (Zhang & Sennrich, 2019)
       https://arxiv.org/abs/1910.07467

Why RMSNorm over LayerNorm?
  - LayerNorm computes both mean (re-centering) and variance (re-scaling).
  - RMSNorm skips re-centering (no mean subtraction) — only re-scales.
  - Result: ~10% faster, same model quality, simpler gradient flow.
  - Used in: LLaMA, Mistral, Qwen, Gemma and most modern LLMs.

Math:
  RMS(x) = sqrt( (1/d) * sum(x_i^2) + eps )
  output  = (x / RMS(x)) * weight

  Equivalently using rsqrt (1/sqrt):
  output  = x * rsqrt( mean(x^2) + eps ) * weight

Qwen3-235B config:
  hidden_size  = 7168   → d_model
  rms_norm_eps = 1e-5   → eps
"""

import torch
from torch import nn


class RMSNorm(nn.Module):
    """
    Normalizes each token vector by its root mean square.

    Each token (one vector of size d_model) is normalized independently.
    A learnable scale parameter (weight) lets the model undo normalization
    if needed — initialized to ones so it starts as identity.

    Args:
        d_model (int): Size of the last dimension (hidden size). e.g. 7168
        eps (float): Small constant to avoid division by zero. e.g. 1e-5
    """

    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        # Learnable per-feature scale, shape (d_model,).
        # ones init → starts as identity (no scaling at the beginning of training).
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (..., d_model).
               Works for any prefix dims: (d_model,), (seq, d_model),
               (batch, seq, d_model), etc.

        Returns:
            Normalized tensor of same shape as x.
        """

        # Step 1: Cast to float32 for numerical stability.
        # Qwen3 trains in bfloat16 (16-bit). Computing mean/sqrt in bfloat16
        # loses precision — bfloat16 has only 7 mantissa bits vs 23 for float32.
        # Temporarily upcast, compute the norm, then cast back at the end.
        input_dtype = x.dtype
        x = x.to(torch.float32)

        # Step 2: Compute mean of squared values over the hidden dimension.
        #
        # dim=-1      → always refers to the last dimension (hidden_size).
        #               Using -1 instead of a hardcoded index (e.g. 2) makes
        #               this work for tensors of any rank.
        #
        # keepdim=True → keeps the collapsed dim as size 1 instead of removing it.
        #               Shape goes: (..., d_model) → (..., 1)
        #               Needed so the division in Step 3 broadcasts correctly
        #               back across all d_model values.
        #               Without keepdim: (..., d_model) / (...,) → shape mismatch.
        mean_sq = x.pow(2).mean(dim=-1, keepdim=True)

        # Step 3: Normalize using rsqrt — reciprocal square root = 1/sqrt(x).
        # Mathematically: x * (1 / sqrt(mean_sq + eps))
        #
        # Why rsqrt instead of sqrt + divide?
        #   - Single fused op → faster, fewer memory round trips on GPU.
        #   - More numerically stable than computing sqrt then dividing separately.
        #
        # eps is added before rsqrt to prevent division by zero when x ≈ 0.
        x_normed = x * torch.rsqrt(mean_sq + self.eps)

        # Step 4: Apply learnable scale and cast back to original dtype.
        # weight shape (d_model,) broadcasts over all leading dims (batch, seq).
        # Cast the entire result at the end — not just the weight — so the
        # multiplication also happens in float32 before the final downcast.
        return (x_normed * self.weight).to(input_dtype)
