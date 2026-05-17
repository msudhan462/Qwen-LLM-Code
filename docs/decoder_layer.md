# Decoder Layer — Visual Mathematical Walkthrough

## What is the Decoder Layer?

One decoder layer is the repeating unit of the transformer. Qwen3 stacks 94 of them. Each layer has two sub-blocks connected by residual connections:

```text
Input x
  │
  ├── RMSNorm → Attention → + ──→ x  (residual add)
  │                         ↑
  │─────────────────────────┘
  │
  ├── RMSNorm → MoE Layer → + ──→ x  (residual add)
  │                          ↑
  │──────────────────────────┘
  │
Output x
```

Each sub-block: **normalize → transform → add back to input**

---

## Pre-Norm Architecture

Qwen3 uses **Pre-Norm** — normalize the input BEFORE the sub-block:

```text
Pre-Norm (Qwen3, LLaMA, modern LLMs):
  x = x + Attention(RMSNorm(x))
  x = x + MoE(RMSNorm(x))

Post-Norm (original Transformer):
  x = RMSNorm(x + Attention(x))
  x = RMSNorm(x + MoE(x))
```

Why Pre-Norm?

```text
Post-Norm problem:
  At initialization, the residual branch is random.
  Adding random output then normalizing makes training very unstable.
  Requires careful learning rate warmup.

Pre-Norm advantage:
  The residual path x is normalized before being transformed.
  The gradient flows cleanly through the residual skip connection.
  More stable training, can use higher learning rates.
```

---

## Residual Connection — Why It Exists

Without residual:

```text
x → Layer1 → Layer2 → Layer3 → ... → Layer94

Problem:
  Gradient must flow through all 94 layers.
  Each layer multiplies the gradient by its Jacobian.
  Small Jacobians: gradient vanishes → early layers don't train.
  Large Jacobians: gradient explodes → training diverges.
```

With residual:

```text
x → Layer1 → x  → Layer2 → x  → ...
     ↑ add ↑       ↑ add ↑
     skip           skip

output = transform(x) + x
```

The residual path (identity skip) gives gradient a direct highway back through all layers.

$$
\frac{\partial \mathcal{L}}{\partial x} = \frac{\partial \mathcal{L}}{\partial \text{out}} \cdot \left(1 + \frac{\partial \text{transform}(x)}{\partial x}\right)
$$

The `1` in `(1 + ...)` means gradient always has a direct path — it cannot vanish completely.

---

## Detailed Forward Pass

### Input

$$
x \in \mathbb{R}^{B \times S \times 7168}
$$

---

### Sub-block 1 — Self-Attention

**Step 1:** Normalize input

$$
x_{norm1} = \text{RMSNorm}_1(x)
$$

Shape unchanged: `(B, S, 7168)`

**Step 2:** Compute attention

$$
a = \text{GQA}(x_{norm1})
$$

Shape unchanged: `(B, S, 7168)`

**Step 3:** Residual add

$$
x = x + a
$$

The original `x` is added back — the attention output is a *correction*, not a replacement.

---

### Sub-block 2 — MoE Feed-Forward

**Step 4:** Normalize updated x

$$
x_{norm2} = \text{RMSNorm}_2(x)
$$

Note: a **second separate** RMSNorm — different learned weights from RMSNorm1.

**Step 5:** Compute MoE output

$$
m,\ \mathcal{L}_{aux} = \text{MoELayer}(x_{norm2})
$$

Shape unchanged: `(B, S, 7168)`

**Step 6:** Residual add

$$
x = x + m
$$

---

### Full Layer in One Equation

$$
x \leftarrow x + \text{GQA}(\text{RMSNorm}_1(x))
$$

$$
x \leftarrow x + \text{MoE}(\text{RMSNorm}_2(x))
$$

---

## What Gets Normalized — Visualization

```text
x  (raw, unnormalized)
│
├── RMSNorm1 ──→  x_norm1 (RMS ≈ 1) ──→ Attention
│                                              │
└──────────────────── + ←─────────────────────┘
           │
           x (updated)
           │
           ├── RMSNorm2 ──→  x_norm2 (RMS ≈ 1) ──→ MoE
           │                                           │
           └───────────────── + ←────────────────────┘
                     │
                  output x
```

Each RMSNorm has its own learned weight vector of shape `(7168,)`.

---

## Why Two Separate RMSNorms?

```text
RMSNorm1 (before attention):
  Attention needs a specific scale of inputs for stable QKV projections.
  RMSNorm1 learns to normalize x to that scale.

RMSNorm2 (before MoE):
  After the attention residual add, x has a different distribution.
  MoE needs its own normalization to work correctly.
  Using the same RMSNorm weights for both would conflict.
```

---

## Auxiliary Loss Propagation

The MoE layer returns an auxiliary load balancing loss alongside the output. The decoder layer must propagate this loss up to the model level so it can be summed and added to the training loss.

```text
MoELayer → (output, aux_loss)
DecoderLayer → (output, aux_loss)    ← passes it up
Model → sum(aux_loss across all 94 layers)
Training loop → total_loss = task_loss + sum(aux_losses)
```

---

## Shape Flow Through One Decoder Layer

```text
Input x
  (B, S, 7168)
       │
  ┌────┴────┐
  │         │
  x   RMSNorm1(x) → (B, S, 7168)
  │         │
  │     GQA attention
  │         │  (B, S, 7168)
  └──── + ──┘
       │
  (B, S, 7168)   ← x updated after attention
       │
  ┌────┴────┐
  │         │
  x   RMSNorm2(x) → (B, S, 7168)
  │         │
  │     MoE Layer  →  (B, S, 7168)  +  aux_loss scalar
  │         │
  └──── + ──┘
       │
  (B, S, 7168)   ← x updated after MoE
       │
   output, aux_loss
```

---

## Qwen3-235B Decoder Layer Config

```text
num_hidden_layers = 94

Per layer:
  input_layernorm (RMSNorm1):    weight shape (7168,)
  post_attention_layernorm (RMSNorm2): weight shape (7168,)
  self_attn (GQA):
    q_proj:   7168 → 8192
    k_proj:   7168 →  512
    v_proj:   7168 →  512
    o_proj:   8192 → 7168
  mlp (MoELayer):
    router gate: 7168 → 128
    128 experts: each 7168 → 1536 → 7168
    1 shared expert: 7168 → 1536 → 7168

Parameters per layer (approximate):
  Attention:      124.8M
  MoE experts:   4,257M  (mostly inactive at inference)
  Norms:           0.01M
  ─────────────────────
  Total per layer: 4,382M ≈ 4.4B

× 94 layers ≈ 235B total parameters
```
