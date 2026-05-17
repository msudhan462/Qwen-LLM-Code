"""
RoPE — Rotary Position Embedding
=================================
Paper: "RoFormer: Enhanced Transformer with Rotary Position Embedding" (Su et al., 2021)
       https://arxiv.org/abs/2104.09864

How it works:
  1. Compute base frequencies θ_i = 1 / (base ^ (2i / d_head))
  2. Build angle table: angles[m, i] = m * θ_i  (outer product)
  3. Precompute cos/sin of those angles and cache as buffers
  4. At forward time: rotate Q and K using rotate_half identity
     x_rotated = x * cos + rotate_half(x) * sin
  5. V is NOT rotated

Qwen3-235B config:
  head_dim                = 128   (hidden_size 7168 / num_heads 64)
  rope_theta (base)       = 1_000_000
  max_position_embeddings = 32768
"""

import torch
from torch import nn


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """
    Rearranges pairs to implement rotation without a full matrix multiply.

    Splits the last dimension into two halves and returns [-x2, x1]:

    Example for d_head=4:
        x            = [x1,  x2,  x3,  x4]
        first half   = [x1,  x2]
        second half  = [x3,  x4]
        rotate_half  = [-x3, -x4,  x1,  x2]

    Note: splitting into two halves (first/second) is equivalent to
    processing consecutive pairs. Both produce a valid rotation.
    Hugging Face and Qwen3 use this half-split convention.
    """
    x1 = x[..., : x.shape[-1] // 2]   # first half  → will become second slot (positive)
    x2 = x[..., x.shape[-1] // 2 :]   # second half → will become first slot (negated)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Applies rotary position embedding to query and key tensors.

    Rotation identity (avoids full matrix multiply):
        x_rotated = x * cos + rotate_half(x) * sin

    Args:
        q:   Query tensor,  shape (batch, seq_len, num_heads, head_dim)
        k:   Key tensor,    shape (batch, seq_len, num_kv_heads, head_dim)
        cos: Cosine table,  shape (seq_len, head_dim)
        sin: Sine table,    shape (seq_len, head_dim)

    Returns:
        q_rotated, k_rotated — same shapes as q and k
    """
    # Unsqueeze to broadcast over batch and heads dims:
    #   (seq_len, head_dim) → (1, seq_len, 1, head_dim)
    cos = cos.unsqueeze(0).unsqueeze(2)
    sin = sin.unsqueeze(0).unsqueeze(2)

    q_rotated = (q * cos) + (rotate_half(q) * sin)
    k_rotated = (k * cos) + (rotate_half(k) * sin)

    return q_rotated, k_rotated


class RoPE(nn.Module):
    """
    Precomputes and caches the cos/sin angle tables for RoPE.

    Tables are stored as buffers — not trained, but move with the model
    to the correct device when you call model.to(device).

    Args:
        head_dim (int):    Size of each attention head vector. e.g. 128
        max_seq_len (int): Maximum sequence length to precompute. e.g. 32768
        base (float):      RoPE base frequency. Qwen3 uses 1_000_000.
    """

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = 32768,
        base: float = 1_000_000.0,
    ):
        super().__init__()

        # Step 1 — One base frequency per pair.
        # θ_i = 1 / (base ^ (2i / d_head))
        # i steps by 2 to index pairs: 0, 2, 4, ..., head_dim-2
        # Shape: (head_dim / 2,)
        i = torch.arange(0, head_dim, 2, dtype=torch.float32)
        freqs = 1.0 / (base ** (i / head_dim))

        # Step 2 — Angle table via outer product.
        # angles[m, j] = position_m * θ_j
        # Shape: (max_seq_len, head_dim / 2)
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        angles = torch.outer(positions, freqs)

        # Step 3 — Expand to full head_dim.
        # Each angle covers both elements of its pair.
        # [θ_0, θ_1, ..., θ_{d/2}] → [θ_0, ..., θ_{d/2}, θ_0, ..., θ_{d/2}]
        # Shape: (max_seq_len, head_dim)
        angles = torch.cat([angles, angles], dim=-1)

        # Register as buffers — persistent=False means not saved in state_dict.
        # These are fully recomputable from head_dim, max_seq_len, base.
        self.register_buffer("cos_table", angles.cos(), persistent=False)
        self.register_buffer("sin_table", angles.sin(), persistent=False)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        seq_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            q:       (batch, seq_len, num_heads, head_dim)
            k:       (batch, seq_len, num_kv_heads, head_dim)
            seq_len: current sequence length — slices the precomputed table

        Returns:
            q_rotated, k_rotated — same shapes as inputs
        """
        # Slice to actual seq length and cast to match q/k dtype (e.g. bfloat16).
        # Tables are stored in float32 for precision; cast happens here.
        cos = self.cos_table[:seq_len].to(q.dtype)
        sin = self.sin_table[:seq_len].to(q.dtype)

        return apply_rope(q, k, cos, sin)
