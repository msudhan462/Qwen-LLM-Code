"""
GQA — Grouped Query Attention
==============================
Paper: "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints"
       (Ainslie et al., 2023) https://arxiv.org/abs/2305.13245

How it works:
  1. Project input x into Q (num_heads), K (num_kv_heads), V (num_kv_heads)
  2. Reshape into per-head vectors
  3. Apply RoPE to Q and K (position encoding)
  4. Expand K and V from num_kv_heads → num_heads (each KV head serves a group of Q heads)
  5. Scaled dot-product attention with causal mask
  6. Concatenate all heads
  7. Project back to hidden_size via o_proj

Qwen3-235B config:
  hidden_size          = 7168
  num_attention_heads  = 64     (Q heads)
  num_key_value_heads  = 4      (K and V heads)
  head_dim             = 128    (hidden_size / num_attention_heads)
  groups               = 16     (64 / 4 — each KV head serves 16 Q heads)
  attention_bias       = False  (no bias on any projection)
"""

import torch
import torch.nn.functional as F
from torch import nn

from config import Qwen3Config
from rope import RoPE


class GroupedQueryAttention(nn.Module):
    """
    Grouped Query Attention as used in Qwen3.

    Reduces KV cache memory by sharing K and V heads across groups of Q heads.
    Quality stays near MHA because attention diversity comes from Q, not K/V.

    Args:
        config (Qwen3Config): Model configuration — all hyperparameters in one object.
    """

    def __init__(self, config: Qwen3Config):
        super().__init__()

        self.num_heads    = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim     = config.head_dim
        self.groups       = config.groups             # how many Q heads share one KV head
        self.scale        = self.head_dim ** -0.5     # 1/sqrt(head_dim) — applied before softmax
        self.dropout      = config.attention_dropout

        # Q projects to full num_heads capacity
        # K and V project to smaller num_kv_heads capacity
        # bias=False — Qwen3 uses no bias on attention projections
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads    * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)

        # Output projection: concatenated heads → hidden_size
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=config.attention_bias)

        # RoPE — precomputes and caches cos/sin tables
        self.rope = RoPE(
            head_dim=self.head_dim,
            max_seq_len=config.max_position_embeddings,
            base=config.rope_theta,
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x:              Input tensor, shape (batch, seq_len, hidden_size)
            attention_mask: Optional boolean mask, shape (batch, 1, seq_len, seq_len)
                            True = keep, False = mask out (causal mask from outside)

        Returns:
            Output tensor, shape (batch, seq_len, hidden_size)
        """
        batch, seq_len, _ = x.shape

        # ── Step 1: Project to Q, K, V ───────────────────────────────────────
        # Q is wide (num_heads), K and V are narrow (num_kv_heads)
        q = self.q_proj(x)   # (batch, seq, num_heads * head_dim)
        k = self.k_proj(x)   # (batch, seq, num_kv_heads * head_dim)
        v = self.v_proj(x)   # (batch, seq, num_kv_heads * head_dim)

        # ── Step 2: Reshape into per-head vectors ────────────────────────────
        # view splits the last dim into (num_heads, head_dim)
        # contiguous() ensures memory layout is packed before view
        q = q.view(batch, seq_len, self.num_heads, self.head_dim)
        k = k.view(batch, seq_len, self.num_kv_heads, self.head_dim)
        v = v.view(batch, seq_len, self.num_kv_heads, self.head_dim)

        # ── Step 3: Apply RoPE to Q and K ────────────────────────────────────
        # V is NOT rotated — position only matters for what to attend to, not what to output
        q, k = self.rope(q, k, seq_len)

        # ── Step 4: Transpose for attention computation ───────────────────────
        # Move heads before seq so matmul operates per-head across seq positions
        # (batch, seq, heads, head_dim) → (batch, heads, seq, head_dim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # ── Step 5: Expand K and V to match num_heads ─────────────────────────
        # K shape: (batch, num_kv_heads, seq, head_dim)
        # Need:    (batch, num_heads,    seq, head_dim)
        #
        # expand() creates a view — no memory is copied, just strides are set.
        # Each KV head is logically repeated `groups` times to serve its Q group.
        #
        # Why expand+reshape instead of repeat_interleave?
        #   expand → zero memory cost (view only)
        #   repeat_interleave → allocates new memory
        k = k.unsqueeze(2).expand(-1, -1, self.groups, -1, -1)
        k = k.reshape(batch, self.num_heads, seq_len, self.head_dim)

        v = v.unsqueeze(2).expand(-1, -1, self.groups, -1, -1)
        v = v.reshape(batch, self.num_heads, seq_len, self.head_dim)

        # ── Step 6: Scaled dot-product attention ──────────────────────────────
        # F.scaled_dot_product_attention:
        #   - Fuses softmax + matmul into one kernel (Flash Attention when available)
        #   - Handles causal masking natively via is_causal=True
        #   - More numerically stable than manual softmax
        #   - Significantly faster and lower memory than manual implementation
        #
        # is_causal=True builds the causal mask internally — token i only attends to 0..i
        # Pass attn_mask only for padding masks (not for causal — is_causal handles that)
        attn_output = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attention_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=attention_mask is None,   # use built-in causal mask when no external mask
            scale=self.scale,
        )
        # attn_output shape: (batch, num_heads, seq, head_dim)

        # ── Step 7: Concatenate heads ─────────────────────────────────────────
        # (batch, num_heads, seq, head_dim) → (batch, seq, num_heads, head_dim)
        attn_output = attn_output.transpose(1, 2).contiguous()

        # Merge head and head_dim dims back into a single hidden vector
        # (batch, seq, num_heads, head_dim) → (batch, seq, num_heads * head_dim)
        attn_output = attn_output.view(batch, seq_len, self.num_heads * self.head_dim)

        # ── Step 8: Output projection ─────────────────────────────────────────
        # Projects concatenated heads back to hidden_size
        # (batch, seq, num_heads * head_dim) → (batch, seq, hidden_size)
        return self.o_proj(attn_output)
