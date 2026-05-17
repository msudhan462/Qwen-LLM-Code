# MLP — SwiGLU Feed-Forward Network Visual Walkthrough

## What is the MLP Block?

After attention collects information across tokens, the MLP processes each token independently to transform its representation. It is the "thinking" step — attention decides what to look at, MLP decides what to do with it.

```text
Transformer layer:
  x → Attention → x          (communicate across tokens)
  x → MLP       → x          (transform each token independently)
```

Every token goes through the same MLP weights — no cross-token interaction here.

---

## Why SwiGLU Over Standard FFN?

Standard FFN (original Transformer):

```text
output = ReLU(x W1 + b1) W2 + b2
```

SwiGLU (used in Qwen3, LLaMA, Gemma):

```text
output = (SiLU(gate_proj(x)) ⊙ up_proj(x)) W_down
```

Key differences:

```text
Standard FFN       SwiGLU
─────────────────────────────────────────────────────
1 up projection    2 up projections (gate + up)
ReLU activation    SiLU (smoother gradient)
additive gate      multiplicative gate (GLU family)
```

The multiplicative gate lets the network control information flow:
- `SiLU(gate)` decides how much of each feature to pass
- `up` holds the actual feature values
- Multiplying them = soft gating

Empirically: SwiGLU consistently outperforms ReLU FFN at the same parameter count.

---

## SiLU Activation

SiLU (Sigmoid Linear Unit), also called Swish:

$$
\text{SiLU}(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}}
$$

```text
x     SiLU(x)
─────────────────
-3    -0.143
-1    -0.269
 0     0.000
 1     0.731
 3     2.857

Properties:
  - Smooth (differentiable everywhere, unlike ReLU)
  - Non-monotonic (slight dip below 0 for negative x)
  - Unbounded above (unlike sigmoid)
  - Self-gated: uses x to gate x
```

Compared to ReLU:

```text
       │
  2.0  │              SiLU ╱
  1.0  │          ╱─────
  0.0  ├──────────────────────
 -0.3  │   ╲─────╱
       │
       -3   -1    0    1    3

ReLU:
  0 for x<0, x for x≥0  (hard cutoff)

SiLU:
  smooth curve, small negative region, grows linearly for large x
```

---

## SwiGLU Formula

$$
\text{SwiGLU}(x, W_g, W_u, W_d) = \left( \text{SiLU}(x W_g) \odot x W_u \right) W_d
$$

Where:
- $W_g$ = gate_proj weights — decides what passes
- $W_u$ = up_proj weights — holds feature values
- $W_d$ = down_proj weights — projects back to hidden_size
- $\odot$ = element-wise multiplication

---

## Step-by-Step Example

### Setup

```text
hidden_size      = 8   (simplified, real = 7168)
intermediate_size = 4  (simplified, real = 1536 per expert)
```

### Input Token

$$
x = [1.0,\ -0.5,\ 0.8,\ 0.3,\ -1.0,\ 0.6,\ 0.2,\ -0.4]
$$

Shape: `(hidden_size,)` = `(8,)`

---

### Step 1 — Gate Projection

$$
g = x W_g \quad W_g \in \mathbb{R}^{8 \times 4}
$$

Example result:

$$
g = [1.2,\ -0.8,\ 0.5,\ -1.5]
$$

---

### Step 2 — Up Projection

$$
u = x W_u \quad W_u \in \mathbb{R}^{8 \times 4}
$$

Example result:

$$
u = [0.9,\ 1.3,\ -0.7,\ 0.4]
$$

---

### Step 3 — Apply SiLU to Gate

$$
\text{SiLU}(g) = g \odot \sigma(g)
$$

Element by element:

$$
\text{SiLU}(1.2)  = 1.2 \times \sigma(1.2)  = 1.2 \times 0.769 = 0.923
$$

$$
\text{SiLU}(-0.8) = -0.8 \times \sigma(-0.8) = -0.8 \times 0.310 = -0.248
$$

$$
\text{SiLU}(0.5)  = 0.5 \times \sigma(0.5)  = 0.5 \times 0.622 = 0.311
$$

$$
\text{SiLU}(-1.5) = -1.5 \times \sigma(-1.5) = -1.5 \times 0.182 = -0.273
$$

$$
\text{SiLU}(g) = [0.923,\ -0.248,\ 0.311,\ -0.273]
$$

---

### Step 4 — Multiply Gate and Up (Element-wise)

$$
h = \text{SiLU}(g) \odot u
$$

$$
h = [0.923,\ -0.248,\ 0.311,\ -0.273] \odot [0.9,\ 1.3,\ -0.7,\ 0.4]
$$

$$
h = [0.831,\ -0.322,\ -0.218,\ -0.109]
$$

The gate controls which features in `u` are amplified vs suppressed:
- Feature 0: gate 0.923 (strong pass) × up 0.9 = 0.831 ✓ passes through
- Feature 1: gate -0.248 (negative) × up 1.3 = -0.322 → sign-flipped
- Feature 2: gate 0.311 × up -0.7 = -0.218 → weak, negative
- Feature 3: gate -0.273 × up 0.4 = -0.109 → suppressed

---

### Step 5 — Down Projection

$$
\text{output} = h W_d \quad W_d \in \mathbb{R}^{4 \times 8}
$$

Projects from intermediate_size → hidden_size:

$$
\text{output} \in \mathbb{R}^8
$$

---

## Shape Flow

```text
Input x
  (batch, seq, hidden_size)
       │
       ├── gate_proj  →  (batch, seq, intermediate_size)
       │                         │
       │                      SiLU(·)
       │                         │
       └── up_proj    →  (batch, seq, intermediate_size)
                                 │
                          element-wise ×
                                 │
                    (batch, seq, intermediate_size)
                                 │
                            down_proj
                                 │
                    (batch, seq, hidden_size)
```

---

## Qwen3-235B Config

```text
This MLP is the expert FFN — used inside MoE layer

hidden_size           = 7168
moe_intermediate_size = 1536   (per expert)

gate_proj: 7168 → 1536
up_proj:   7168 → 1536
down_proj: 1536 → 7168

Parameters per expert:
  gate_proj: 7168 × 1536 = 11.0M
  up_proj:   7168 × 1536 = 11.0M
  down_proj: 1536 × 7168 = 11.0M
  ─────────────────────────────
  Total per expert:        33.0M

× 128 experts = 4.2B parameters in FFN experts alone
+ 1 shared expert (same size)
```

Why `intermediate_size = 1536` and not larger?

```text
Standard dense FFN uses intermediate_size ≈ 4 × hidden_size = 28672
MoE distributes this capacity across many experts.
Each expert is smaller but only 8 of 128 are active per token.
Active FLOPs stay manageable while total parameters scale up.
```

---

## No Bias

```text
gate_proj  bias=False
up_proj    bias=False
down_proj  bias=False
```

At this scale, bias adds marginal quality but increases communication overhead in distributed training. Modern LLMs consistently drop bias from FFN layers.
