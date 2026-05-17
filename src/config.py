"""
Qwen3MoE Model Configuration
==============================
Single source of truth for all model hyperparameters.
Pass a Qwen3Config instance to any model block instead of individual arguments.

Usage:
    from config import Qwen3Config

    cfg = Qwen3Config()                          # Qwen3-235B-A22B defaults
    cfg = Qwen3Config(num_hidden_layers=2)       # override for quick testing
    cfg = Qwen3Config.small()                    # tiny debug config
"""

from dataclasses import dataclass, field


@dataclass
class Qwen3Config:
    """
    All hyperparameters for Qwen3 MoE in one place.

    Defaults match the Qwen3-235B-A22B published config.
    Override any field to experiment or debug with smaller models.
    """

    # ── Vocabulary & Dimensions ───────────────────────────────────────────────
    vocab_size: int   = 151936   # number of tokens in the vocabulary
    hidden_size: int  = 7168     # dimension of every hidden state vector

    # ── Transformer Depth ─────────────────────────────────────────────────────
    num_hidden_layers: int = 94  # number of decoder layers stacked

    # ── Attention ─────────────────────────────────────────────────────────────
    num_attention_heads: int  = 64   # Q heads per layer
    num_key_value_heads: int  = 4    # K and V heads per layer (GQA)
    attention_dropout: float  = 0.0  # dropout on attention weights (0 at inference)

    # head_dim is derived — not set directly.
    # Stored as a property so it's always consistent with hidden_size / num_attention_heads.

    # ── RoPE (Rotary Position Embedding) ──────────────────────────────────────
    rope_theta: float              = 1_000_000.0  # base frequency for RoPE
    max_position_embeddings: int   = 32768         # max sequence length for RoPE table

    # ── MoE (Mixture of Experts) ──────────────────────────────────────────────
    num_experts: int              = 128    # total routed experts per MoE layer
    num_experts_per_tok: int      = 8      # top-k experts activated per token
    num_shared_experts: int       = 1      # always-active experts (not routed)
    moe_intermediate_size: int    = 1536   # FFN intermediate size per expert
    router_aux_loss_coef: float   = 0.001  # weight of load balancing auxiliary loss

    # ── Normalization ─────────────────────────────────────────────────────────
    rms_norm_eps: float = 1e-5   # epsilon in RMSNorm to avoid division by zero

    # ── Misc ──────────────────────────────────────────────────────────────────
    attention_bias: bool = False  # no bias on Q/K/V/O projections
    mlp_bias: bool       = False  # no bias on FFN gate/up/down projections

    @property
    def head_dim(self) -> int:
        """Dimension of each attention head. Always hidden_size / num_attention_heads."""
        return self.hidden_size // self.num_attention_heads

    @property
    def groups(self) -> int:
        """Number of Q heads per KV head (GQA group size)."""
        return self.num_attention_heads // self.num_key_value_heads

    def __post_init__(self):
        assert self.hidden_size % self.num_attention_heads == 0, (
            f"hidden_size ({self.hidden_size}) must be divisible by "
            f"num_attention_heads ({self.num_attention_heads})"
        )
        assert self.num_attention_heads % self.num_key_value_heads == 0, (
            f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
            f"num_key_value_heads ({self.num_key_value_heads})"
        )

    @classmethod
    def small(cls) -> "Qwen3Config":
        """Tiny config for fast local testing — fits on a single GPU with little RAM."""
        return cls(
            vocab_size=1024,
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=8,
            num_key_value_heads=2,
            num_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=128,
            max_position_embeddings=512,
        )

    def __repr__(self) -> str:
        return (
            f"Qwen3Config(\n"
            f"  vocab_size={self.vocab_size},\n"
            f"  hidden_size={self.hidden_size},\n"
            f"  num_hidden_layers={self.num_hidden_layers},\n"
            f"  num_attention_heads={self.num_attention_heads},\n"
            f"  num_key_value_heads={self.num_key_value_heads},\n"
            f"  head_dim={self.head_dim},\n"
            f"  groups={self.groups},\n"
            f"  num_experts={self.num_experts},\n"
            f"  num_experts_per_tok={self.num_experts_per_tok},\n"
            f"  moe_intermediate_size={self.moe_intermediate_size},\n"
            f"  rope_theta={self.rope_theta},\n"
            f"  max_position_embeddings={self.max_position_embeddings},\n"
            f"  rms_norm_eps={self.rms_norm_eps},\n"
            f")"
        )
