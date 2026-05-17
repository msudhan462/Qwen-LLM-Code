# GQA — Grouped Query Attention Visual Walkthrough

## Starting Point — What You Already Know (MHA)

In Multi-Head Attention every head has its own Q, K, V projections:

```text
num_heads = 4

Q heads:  [Q0, Q1, Q2, Q3]
K heads:  [K0, K1, K2, K3]
V heads:  [V0, V1, V2, V3]

Each Qi attends to its own Ki and Vi independently.
```

Memory cost of KV cache (what gets stored per token):

```text
2 × num_heads × head_dim × num_layers × bytes_per_element

For a 94-layer model with 64 heads and head_dim=128 at bfloat16:
  2 × 64 × 128 × 94 × 2 bytes = ~3 GB per token in context
```

This is the problem GQA solves.

---

## The Spectrum — MHA → GQA → MQA

```text
MHA  (Multi-Head Attention)
  Q heads: 4    K heads: 4    V heads: 4
  Every Q head has its own K and V.
  Best quality, highest memory cost.

  Q0 → K0, V0
  Q1 → K1, V1
  Q2 → K2, V2
  Q3 → K3, V3

─────────────────────────────────────────────────

GQA  (Grouped Query Attention)          ← Qwen3 uses this
  Q heads: 4    K heads: 2    V heads: 2
  Q heads are split into groups. Each group shares one K and V.

  Group 0:  Q0, Q1  →  K0, V0
  Group 1:  Q2, Q3  →  K1, V1

─────────────────────────────────────────────────

MQA  (Multi-Query Attention)
  Q heads: 4    K heads: 1    V heads: 1
  All Q heads share the same single K and V.

  Q0 → K0, V0
  Q1 → K0, V0
  Q2 → K0, V0
  Q3 → K0, V0
  Lowest memory, slight quality drop.
```

GQA is the generalization — MHA is GQA with `num_kv_heads = num_heads`, MQA is GQA with `num_kv_heads = 1`.

---

## Qwen3-235B Config

```text
num_attention_heads  = 64    (Q heads)
num_key_value_heads  = 4     (K and V heads)
head_dim             = 128
hidden_size          = 7168

groups = num_attention_heads / num_key_value_heads = 64 / 4 = 16

Each K/V head serves 16 Q heads.
```

KV cache memory saving vs MHA:

```text
MHA  KV cache: proportional to 64 heads
GQA  KV cache: proportional to  4 heads   → 16× smaller KV cache
```

---

## Projection Shapes

Given input `x` of shape `(batch, seq_len, hidden_size)`:

$$
Q = x W_Q \quad W_Q \in \mathbb{R}^{d_{model} \times (n_h \cdot d_{head})}
$$

$$
K = x W_K \quad W_K \in \mathbb{R}^{d_{model} \times (n_{kv} \cdot d_{head})}
$$

$$
V = x W_V \quad W_V \in \mathbb{R}^{d_{model} \times (n_{kv} \cdot d_{head})}
$$

Where:
- $n_h$ = num_attention_heads = 64
- $n_{kv}$ = num_key_value_heads = 4
- $d_{head}$ = head_dim = 128

Concrete output shapes after projection:

```text
Q: (batch, seq, 64 × 128) = (batch, seq, 8192)
K: (batch, seq,  4 × 128) = (batch, seq,  512)
V: (batch, seq,  4 × 128) = (batch, seq,  512)
```

After reshaping into heads:

```text
Q: (batch, seq, 64, 128)
K: (batch, seq,  4, 128)
V: (batch, seq,  4, 128)
```

---

## The Core Problem — Shape Mismatch

Attention requires Q and K to have matching head counts for the dot product:

$$
\text{scores} = \frac{Q K^T}{\sqrt{d_{head}}}
$$

```text
Q: (batch, seq, 64, 128)
K: (batch, seq,  4, 128)   ← only 4 heads, can't dot with 64
```

We need K and V expanded from 4 heads → 64 heads before computing attention.

---

## The Fix — Repeat K and V

Each KV head is repeated `groups` times:

$$
\text{groups} = \frac{n_h}{n_{kv}} = \frac{64}{4} = 16
$$

```text
K before repeat:   (batch, seq, 4, 128)
K after repeat:    (batch, seq, 64, 128)

K head 0 repeated 16 times → serves Q heads 0–15
K head 1 repeated 16 times → serves Q heads 16–31
K head 2 repeated 16 times → serves Q heads 32–47
K head 3 repeated 16 times → serves Q heads 48–63
```

Visually (simplified to 4 Q heads, 2 KV heads):

```text
K before:
  [K0, K1]

K after repeat (groups=2):
  [K0, K0, K1, K1]
   ↑    ↑   ↑   ↑
   Q0  Q1  Q2  Q3
```

In PyTorch this is done with `repeat_interleave` or `expand` + `reshape` — no new memory allocation needed with `expand`.

---

## Step-by-Step Example

### Setup

```text
batch     = 1
seq_len   = 3
num_heads = 4       (Q heads)
num_kv    = 2       (K, V heads)
head_dim  = 4
groups    = 4 / 2 = 2
```

### Input Tokens

```text
3 tokens, hidden_size = 8  (num_heads × head_dim = 4 × 4 / 2, simplified)

token 0 → [1, 0, 1, 0, 1, 0, 1, 0]
token 1 → [0, 1, 0, 1, 0, 1, 0, 1]
token 2 → [1, 1, 0, 0, 1, 1, 0, 0]
```

---

### Step 1 — Project to Q, K, V

After linear projections and reshape:

```text
Q shape: (1, 3, 4, 4)   ← 4 Q heads, head_dim=4
K shape: (1, 3, 2, 4)   ← 2 KV heads
V shape: (1, 3, 2, 4)

Example K at seq pos 0:
  K head 0 → [0.5,  0.3, -0.1,  0.8]
  K head 1 → [0.2, -0.4,  0.6,  0.1]
```

---

### Step 2 — Apply RoPE to Q and K

```text
Q heads rotated by their token position
K heads rotated by their token position
V unchanged
```

---

### Step 3 — Expand K and V

Repeat each KV head `groups=2` times:

```text
K before: shape (1, 3, 2, 4)
  heads: [K0, K1]

K after:  shape (1, 3, 4, 4)
  heads: [K0, K0, K1, K1]
           ↑   ↑   ↑   ↑
           Q0  Q1  Q2  Q3
```

Same for V.

```text
No new data is stored — expand() creates a view with repeated strides.
```

---

### Step 4 — Scaled Dot-Product Attention (per head)

For each Q head $h$, compute attention over all seq positions:

$$
\text{scores}_h = \frac{Q_h \cdot K_h^T}{\sqrt{d_{head}}}
$$

$$
\text{weights}_h = \text{softmax}(\text{scores}_h + \text{mask})
$$

$$
\text{out}_h = \text{weights}_h \cdot V_h
$$

Shape trace for one head:

```text
Q_h:      (batch, seq_q, head_dim)    = (1, 3, 4)
K_h^T:    (batch, head_dim, seq_k)    = (1, 4, 3)

scores:   (batch, seq_q, seq_k)       = (1, 3, 3)   ← attention matrix
weights:  (batch, seq_q, seq_k)       = (1, 3, 3)   after softmax
V_h:      (batch, seq_k, head_dim)    = (1, 3, 4)

out_h:    (batch, seq_q, head_dim)    = (1, 3, 4)
```

The scale factor $\sqrt{d_{head}}$:

$$
\frac{1}{\sqrt{4}} = 0.5
$$

Without scaling, large head_dim → large dot products → softmax saturates → gradients vanish.

---

### Step 5 — Causal Mask

For autoregressive generation, token $i$ can only attend to positions $\leq i$:

```text
Mask (lower triangular, -inf where masked):

        pos 0   pos 1   pos 2
tok 0 [  0.0,   -inf,   -inf ]
tok 1 [  0.0,    0.0,   -inf ]
tok 2 [  0.0,    0.0,    0.0 ]

Added to scores before softmax.
-inf → 0 after softmax (e^-inf = 0).
```

---

### Step 6 — Concatenate All Heads

After computing attention for all 4 heads:

```text
out head 0: (1, 3, 4)
out head 1: (1, 3, 4)
out head 2: (1, 3, 4)
out head 3: (1, 3, 4)

concat → (1, 3, 16)   = (batch, seq, num_heads × head_dim)
```

---

### Step 7 — Output Projection

$$
\text{output} = \text{concat} \cdot W_O \quad W_O \in \mathbb{R}^{(n_h \cdot d_{head}) \times d_{model}}
$$

```text
input:  (1, 3, 16)
W_O:    (16, 8)
output: (1, 3, 8)   = (batch, seq, hidden_size)
```

Shape is back to `(batch, seq, hidden_size)` — same as input.

---

## Full Shape Flow (Qwen3 scale)

```text
Input x
  (batch, seq, 7168)
       │
       ├── W_Q ──→  Q: (batch, seq, 8192)  reshape → (batch, seq, 64, 128)
       ├── W_K ──→  K: (batch, seq,  512)  reshape → (batch, seq,  4, 128)
       └── W_V ──→  V: (batch, seq,  512)  reshape → (batch, seq,  4, 128)
                                                              │
                                                        RoPE on Q and K
                                                              │
                                                     K expand → (batch, seq, 64, 128)
                                                     V expand → (batch, seq, 64, 128)
                                                              │
                                                   Scaled dot-product attention
                                                              │
                                                    out: (batch, seq, 64, 128)
                                                              │
                                                    reshape → (batch, seq, 8192)
                                                              │
                                                         W_O (8192 → 7168)
                                                              │
                                                    output: (batch, seq, 7168)
```

---

## Why GQA Works Well

Each group of Q heads attends to the same K and V — this works because:

```text
Different Q heads learn to look for different patterns.
But the keys and values (what's available to look at) don't need to differ per head.
The diversity of attention comes from Q, not K/V.
```

Empirically: GQA with 4 KV heads matches MHA quality while saving 16× KV cache memory.

---

## Qwen3 Projection Layer Sizes

```text
q_proj:    7168 → 8192    (64 heads × 128)
k_proj:    7168 →  512    ( 4 heads × 128)
v_proj:    7168 →  512    ( 4 heads × 128)
o_proj:    8192 → 7168
```

Parameters in attention alone per layer:

```text
q_proj: 7168 × 8192  = 58.7M
k_proj: 7168 ×  512  =  3.7M
v_proj: 7168 ×  512  =  3.7M
o_proj: 8192 × 7168  = 58.7M
                      ───────
Total per layer:      124.8M
× 94 layers:          11.7B  (attention only)
```

---

## GQA vs MHA vs MQA Summary

```text
                MHA         GQA (Qwen3)    MQA
────────────────────────────────────────────────────
Q heads          64              64          64
KV heads         64               4           1
KV cache size   64×              4×          1×
Quality        best          near-best     slight drop
Used in        GPT-2        Qwen3, LLaMA3  early work
```

---

## What You Need to Build

```text
1. q_proj, k_proj, v_proj    → nn.Linear layers (no bias in Qwen3)
2. o_proj                    → nn.Linear (no bias)
3. reshape Q, K, V into heads
4. apply RoPE to Q and K     → reuse rope.py
5. expand K, V from num_kv_heads → num_heads
6. scaled dot-product attention + causal mask
7. concat heads
8. output projection
```

PyTorch has `F.scaled_dot_product_attention` — use it. It fuses steps 6 internally and uses Flash Attention when available.
