# MoE Router — Visual Mathematical Walkthrough

## What is the Router?

In a Mixture of Experts layer, the router decides which experts each token should be sent to. It is a small learned gating network that runs before the experts.

```text
Input token x
     │
  Router  ──→  scores for all 128 experts
     │
  Top-8   ──→  select 8 highest-scoring experts
     │
  Weights ──→  normalize scores for the 8 selected experts
     │
Token sent to 8 experts, outputs weighted and summed
```

The router learns which experts specialize in which kinds of tokens. Routing is per-token — different tokens in the same sequence go to different experts.

---

## Why Sparse Routing?

Dense MoE: every token visits every expert → same cost as having all experts active.

Sparse MoE: each token visits only top-k experts out of num_experts.

```text
Qwen3-235B:
  num_experts         = 128
  num_experts_per_tok = 8      (top-k = 8)
  active fraction     = 8/128  = 6.25%

  Total parameters in experts: 128 × 33M = 4.2B
  Active parameters per token:   8 × 33M = 264M

Large capacity, small compute cost per token.
```

---

## Router Formula

### Step 1 — Compute Logits

Linear projection from hidden_size to num_experts (no bias):

$$
\text{logits} = x W_r \quad W_r \in \mathbb{R}^{d_{model} \times n_{experts}}
$$

Shape: `(batch, seq, num_experts)` = `(B, S, 128)`

---

### Step 2 — Softmax Over All Experts

$$
\text{scores}_i = \frac{e^{\text{logits}_i}}{\sum_{j=1}^{128} e^{\text{logits}_j}}
$$

Shape stays: `(B, S, 128)`

All 128 scores sum to 1 per token.

---

### Step 3 — Top-k Selection

For each token, keep the 8 highest scores:

$$
\text{top\_indices} = \text{argtop-k}(\text{scores},\ k=8)
$$

$$
\text{top\_scores} = \text{scores}[\text{top\_indices}]
$$

Shape of top_scores: `(B, S, 8)`

---

### Step 4 — Renormalize (optional but common)

Normalize the 8 selected scores so they sum to 1:

$$
\text{weights}_i = \frac{\text{top\_scores}_i}{\sum_{j=1}^{8} \text{top\_scores}_j}
$$

This ensures the weighted sum of expert outputs has the right scale.

---

### Step 5 — Weighted Combination

Each token's output = weighted sum of its 8 expert outputs:

$$
\text{out}(x) = \sum_{i \in \text{top-k}} \text{weights}_i \cdot \text{Expert}_i(x)
$$

---

## Step-by-Step Example

### Setup

```text
num_experts = 6  (simplified, real = 128)
top_k       = 2  (simplified, real = 8)
hidden_size = 4  (simplified, real = 7168)
```

### Input Token

$$
x = [0.5,\ -0.3,\ 0.8,\ 0.1]
$$

---

### Step 1 — Router Logits

After linear projection W_r:

$$
\text{logits} = [1.2,\ -0.5,\ 0.8,\ -1.1,\ 0.3,\ 2.0]
$$

---

### Step 2 — Softmax

$$
e^{\text{logits}} = [3.32,\ 0.61,\ 2.23,\ 0.33,\ 1.35,\ 7.39]
$$

$$
\text{sum} = 15.23
$$

$$
\text{scores} = [0.218,\ 0.040,\ 0.146,\ 0.022,\ 0.089,\ 0.485]
$$

---

### Step 3 — Top-2 Selection

```text
Expert 5: score 0.485  ← highest
Expert 0: score 0.218  ← second
Expert 2: score 0.146
Expert 4: score 0.089
Expert 1: score 0.040
Expert 3: score 0.022
```

Selected: Expert 5 and Expert 0

$$
\text{top\_scores} = [0.485,\ 0.218]
$$

$$
\text{top\_indices} = [5,\ 0]
$$

---

### Step 4 — Renormalize

$$
\text{sum} = 0.485 + 0.218 = 0.703
$$

$$
\text{weights} = \left[ \frac{0.485}{0.703},\ \frac{0.218}{0.703} \right] = [0.690,\ 0.310]
$$

---

### Step 5 — Combine Expert Outputs

Assume:

```text
Expert 5 output: [0.9,  0.3, -0.1,  0.5]
Expert 0 output: [0.2, -0.4,  0.7,  0.1]
```

Weighted sum:

$$
\text{out} = 0.690 \times [0.9,\ 0.3,\ -0.1,\ 0.5] + 0.310 \times [0.2,\ -0.4,\ 0.7,\ 0.1]
$$

$$
\text{out} = [0.683,\ 0.083,\ 0.148,\ 0.376]
$$

---

## Load Balancing — The Key Challenge

Without any constraint, the router can collapse — it always sends all tokens to a few popular experts and ignores the rest.

```text
Collapsed routing (bad):
  Expert 0 → receives 90% of tokens
  Expert 1 → receives 8% of tokens
  Experts 2–127 → receive almost nothing

Problem: unused experts waste parameters.
         Expert 0 is a bottleneck, can't scale.
```

The fix: **auxiliary load balancing loss** added to the training loss.

---

## Load Balancing Loss

For each expert $i$:

$$
f_i = \frac{\text{number of tokens routed to expert } i}{\text{total tokens}}
$$

$$
P_i = \frac{1}{T} \sum_{t=1}^{T} \text{scores}_{t,i}
$$

Where:
- $f_i$ = actual fraction of tokens that landed at expert $i$
- $P_i$ = average routing probability for expert $i$ across all tokens

Auxiliary loss:

$$
\mathcal{L}_{aux} = \alpha \cdot n_{experts} \cdot \sum_{i=1}^{n_{experts}} f_i \cdot P_i
$$

- $\alpha$ is a small coefficient (e.g. 0.001) — keeps the aux loss small relative to main loss
- $n_{experts}$ is a normalization constant
- Minimizing $f_i \cdot P_i$ pushes tokens toward equal distribution

```text
Uniform load (ideal):
  f_i = 1/128 ≈ 0.0078 for all i
  P_i = 1/128 ≈ 0.0078 for all i

Loss pushes routing toward this ideal without forcing it.
```

---

## Router Shape Flow

```text
Input x
  (batch, seq, hidden_size)  =  (B, S, 7168)
       │
  gate linear (no bias)
       │
  logits
  (B, S, 128)
       │
  softmax over last dim
       │
  scores
  (B, S, 128)
       │
  top-k (k=8)
       │
  top_scores   (B, S, 8)
  top_indices  (B, S, 8)   ← which expert each slot maps to
       │
  renormalize top_scores
       │
  routing_weights  (B, S, 8)   sum to 1 per token
```

---

## Qwen3-235B Router Config

```text
hidden_size           = 7168
num_experts           = 128
num_experts_per_tok   = 8     (top-k)
router_aux_loss_coef  = 0.001
num_shared_experts    = 1     (always active, not routed)

Router parameters:
  gate linear: 7168 × 128 = 917,504 ≈ 0.9M   (tiny vs the expert weights)
```

---

## Shared Expert — Always Active

Qwen3 adds one shared expert that receives every token regardless of routing:

```text
Normal experts:  128 total, 8 active per token (routed)
Shared expert:   1 total,   1 always active    (not routed)

Per-token active experts: 8 routed + 1 shared = 9 total
```

The shared expert captures common patterns that every token needs, freeing the routed experts to specialize.

```text
Final output = shared_expert(x) + Σ weights_i × expert_i(x)
                                    i ∈ top-8
```
