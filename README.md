# Qwen3 — From Scratch Implementation

Qwen3 235B-A22B built block by block in PyTorch. Every file has a matching `.md` explanation file with math, diagrams, and step-by-step examples.

## Model Identity

- **235B** total parameters, **22B** active per token (hence A22B)
- Mixture of Experts (MoE) — 128 experts per layer, top-8 active per token + 1 shared expert
- Grouped Query Attention (GQA) — 64 Q heads, 4 KV heads (16× KV cache reduction vs MHA)
- SwiGLU feed-forward, RMSNorm, RoPE positional encoding
- 94 decoder layers, hidden size 7168, vocab 151936

---

## File Map

```
README.md

src/
  config.py          ← START HERE — all hyperparameters in one place

  rmsnorm.py         Block 1 — Root Mean Square Layer Normalization
  rope.py            Block 2 — Rotary Position Embedding
  gqa.py             Block 3 — Grouped Query Attention
  mlp.py             Block 4 — SwiGLU Feed-Forward Network (one expert)
  moe_router.py      Block 5 — Sparse Top-k Router
  moe_layer.py       Block 6 — Full MoE Layer (router + experts + shared expert)
  decoder_layer.py   Block 7 — Single Transformer Decoder Block
  model.py           Block 8 — Full Base Model (embedding + 94 layers + norm)
  causal_lm.py       Block 9 — Language Model Head + generation

docs/
  rmsnorm.md         ← math + visual walkthrough for Block 1
  rope.md            ← math + visual walkthrough for Block 2
  gqa.md             ← math + visual walkthrough for Block 3
  mlp.md             ← math + visual walkthrough for Block 4
  moe_router.md      ← math + visual walkthrough for Block 5
  moe_layer.md       ← math + visual walkthrough for Block 6
  decoder_layer.md   ← math + visual walkthrough for Block 7
  model.md           ← math + visual walkthrough for Block 8
  causal_lm.md       ← math + visual walkthrough for Block 9
```

---

## Dependency Chain

```
config.py
    │
    ├── rmsnorm.py
    ├── rope.py
    ├── mlp.py
    │
    ├── gqa.py             ← imports config, rope
    ├── moe_router.py      ← imports config
    ├── moe_layer.py       ← imports config, mlp, moe_router
    ├── decoder_layer.py   ← imports config, rmsnorm, gqa, moe_layer
    ├── model.py           ← imports config, rmsnorm, decoder_layer
    └── causal_lm.py       ← imports config, model
```

Lower-level blocks (RMSNorm, RoPE, MLP) take explicit arguments — they are general utilities.
All higher-level blocks take a single `Qwen3Config` instance.

---

## Config — How to Control Everything

All hyperparameters live in `config.py`. Edit one file, changes propagate everywhere.

```python
from config import Qwen3Config

# Full Qwen3-235B-A22B (default)
cfg = Qwen3Config()

# Override specific values
cfg = Qwen3Config(num_hidden_layers=4, num_experts=8)

# Tiny debug config — fits on CPU/single small GPU
cfg = Qwen3Config.small()
```

Key config fields:

| Field | Default | Description |
|-------|---------|-------------|
| `vocab_size` | 151936 | Vocabulary size |
| `hidden_size` | 7168 | Hidden dimension |
| `num_hidden_layers` | 94 | Number of decoder layers |
| `num_attention_heads` | 64 | Q attention heads |
| `num_key_value_heads` | 4 | KV heads (GQA) |
| `num_experts` | 128 | Total routed experts per MoE layer |
| `num_experts_per_tok` | 8 | Active experts per token |
| `moe_intermediate_size` | 1536 | Expert FFN inner dimension |
| `rope_theta` | 1_000_000 | RoPE base frequency |
| `max_position_embeddings` | 32768 | Max sequence length |
| `rms_norm_eps` | 1e-5 | RMSNorm epsilon |
| `router_aux_loss_coef` | 0.001 | MoE load balancing loss weight |

Derived (computed automatically, not set directly):

| Property | Formula | Value |
|----------|---------|-------|
| `head_dim` | `hidden_size / num_attention_heads` | 128 |
| `groups` | `num_attention_heads / num_key_value_heads` | 16 |

---

## Quick Start

```python
import sys
sys.path.insert(0, "src")

from config import Qwen3Config
from causal_lm import Qwen3MoEForCausalLM
import torch

# Use small config for testing
cfg = Qwen3Config.small()
model = Qwen3MoEForCausalLM(cfg)

input_ids = torch.randint(0, cfg.vocab_size, (1, 16))

# Inference
output = model(input_ids)
print(output.logits.shape)   # (1, 16, vocab_size)

# Training (pass labels)
labels = torch.randint(0, cfg.vocab_size, (1, 16))
output = model(input_ids, labels=labels)
print(output.loss)           # cross-entropy + aux_loss

# Generation
tokens = model.generate(input_ids, max_new_tokens=20, temperature=0.8)
print(tokens.shape)          # (1, 36)
```

---

## Architecture Summary

```
input_ids (B, S)
    │
    Embedding  151936 × 7168
    │
    ┌─────────────────────────── × 94 layers ───────────────────────────┐
    │  RMSNorm → GQA (64Q / 4KV heads, RoPE) → residual add            │
    │  RMSNorm → MoELayer (128 experts, top-8 + 1 shared) → residual   │
    └────────────────────────────────────────────────────────────────────┘
    │
    Final RMSNorm
    │
    LM Head  7168 → 151936  (weight tied to embedding)
    │
    logits (B, S, 151936)
```

---

## Key Design Decisions

**GQA over MHA** — 4 KV heads vs 64 Q heads gives 16× smaller KV cache at inference with minimal quality loss.

**MoE over dense FFN** — 128 experts × 33M params = 4.2B FFN capacity, but only 8+1 active per token = 297M active FFN compute. Capacity scales without proportional compute cost.

**RoPE with base 1,000,000** — Higher base than standard (10,000) allows better extrapolation to long contexts. Supports up to 131,072 tokens with YaRN scaling.

**Pre-Norm (RMSNorm before sub-block)** — More stable training than Post-Norm; gradients flow cleanly through residual connections.

**Weight tying (embedding ↔ LM head)** — Saves 1.1B parameters and improves consistency between input token representations and output token predictions.

**Auxiliary load balancing loss** — Prevents expert collapse (all tokens going to same few experts). Each MoE layer adds `α × n_experts × Σ(f_i × P_i)` to the training loss.

---

## Build Order (for learning)

Each block was built and understood before the next:

```
1. RMSNorm       — simplest, no dependencies
2. RoPE          — needs head_dim only
3. GQA           — needs RoPE
4. MLP (SwiGLU)  — standalone expert FFN
5. MoE Router    — standalone gating network
6. MoE Layer     — combines MLP + Router
7. Decoder Layer — combines GQA + MoE + RMSNorm
8. Model         — stacks Decoder Layers + Embedding
9. CausalLM      — Model + LM head
```

Each `.md` file covers the block's math, intuition, shape flow, and step-by-step numerical example before any code is written.
