# MoE Layer — Visual Mathematical Walkthrough

## What is the MoE Layer?

The MoE (Mixture of Experts) layer replaces the standard dense MLP in each transformer block. Instead of one large MLP that every token goes through, there are 128 small MLPs (experts) — and each token only activates 8 of them.

```text
Dense transformer:
  Every token → one large MLP

MoE transformer (Qwen3):
  Every token → Router → 8 out of 128 experts + 1 shared expert
```

---

## Full MoE Layer Architecture

```text
Input x  (batch, seq, 7168)
     │
     ├──────────────────────────────────────────┐
     │                                          │
  Router                               Shared Expert (always on)
  selects top-8                        processes ALL tokens
     │                                          │
  Expert 0  ┐                                   │
  Expert 1  │                                   │
  Expert 2  │  only 8 of 128                    │
  Expert 3  │  are active                       │
  Expert 4  │  per token                        │
  Expert 5  │                                   │
  Expert 6  │                                   │
  Expert 7  ┘                                   │
     │                                          │
  Weighted sum of 8 expert outputs              │
     │                                          │
     └──────────────── add ───────────────────┘
                        │
                   Output (batch, seq, 7168)
```

---

## Why a Shared Expert?

The 128 routed experts learn to specialize. But some transformations are universally useful for every token (e.g. basic feature extraction). Rather than wasting routing capacity on experts that always get selected, Qwen3 adds one shared expert that every token always uses.

```text
Without shared expert:
  8 active experts per token, some become "generalists" always selected
  → wastes routing capacity

With shared expert:
  1 generalist always active
  8 specialists selected by router
  → cleaner specialization in routed experts
```

---

## Token Dispatch — The Core Engineering Challenge

The key difficulty in MoE is efficiently routing different tokens to different experts. Tokens in the same batch go to different experts — you can't just batch them all together.

### Naive approach (slow)

```text
For each token:
  For each selected expert:
    run expert(token)
    store result

→ no GPU parallelism, extremely slow
```

### Efficient approach (used in practice)

```text
1. Flatten all tokens: (batch, seq, hidden) → (num_tokens, hidden)

2. For each expert i:
   a. Find which tokens selected expert i
   b. Gather those tokens
   c. Run expert i on that batch of tokens
   d. Scatter results back

3. Multiply each result by its routing weight

4. Sum contributions per token (each token has 8 contributions)
```

---

## Step-by-Step Example

### Setup

```text
batch     = 1
seq_len   = 4      (4 tokens)
hidden    = 4      (simplified)
num_experts = 4
top_k       = 2
```

### Tokens and Routing

```text
Token 0: x0 = [1.0,  0.5, -0.3,  0.8]   → experts [2, 0]  weights [0.7, 0.3]
Token 1: x1 = [0.2, -0.1,  0.9,  0.4]   → experts [1, 3]  weights [0.6, 0.4]
Token 2: x2 = [0.8,  0.3,  0.1, -0.5]   → experts [0, 2]  weights [0.5, 0.5]
Token 3: x3 = [0.1,  0.7, -0.2,  0.3]   → experts [3, 1]  weights [0.8, 0.2]
```

### Expert Assignment

```text
Expert 0: tokens [0, 2]   (token 0 with weight 0.3, token 2 with weight 0.5)
Expert 1: tokens [1, 3]   (token 1 with weight 0.6, token 3 with weight 0.2)
Expert 2: tokens [0, 2]   (token 0 with weight 0.7, token 2 with weight 0.5)
Expert 3: tokens [1, 3]   (token 1 with weight 0.4, token 3 with weight 0.8)
```

### Process Each Expert

```text
Expert 0 processes [x0, x2]:
  out_e0_t0 = Expert0(x0)   ← result for token 0
  out_e0_t2 = Expert0(x2)   ← result for token 2

Expert 1 processes [x1, x3]:
  out_e1_t1 = Expert1(x1)
  out_e1_t3 = Expert1(x3)

Expert 2 processes [x0, x2]:
  out_e2_t0 = Expert2(x0)
  out_e2_t2 = Expert2(x2)

Expert 3 processes [x1, x3]:
  out_e3_t1 = Expert3(x1)
  out_e3_t3 = Expert3(x3)
```

### Weighted Sum Per Token

```text
Token 0 output = 0.7 × out_e2_t0  +  0.3 × out_e0_t0
Token 1 output = 0.6 × out_e1_t1  +  0.4 × out_e3_t1
Token 2 output = 0.5 × out_e0_t2  +  0.5 × out_e2_t2
Token 3 output = 0.8 × out_e3_t3  +  0.2 × out_e1_t3
```

---

## Adding the Shared Expert

Shared expert runs on all tokens regardless:

```text
shared_out = SharedExpert(x)    ← processes all 4 tokens

Token 0 final = shared_out[0] + 0.7 × out_e2_t0 + 0.3 × out_e0_t0
Token 1 final = shared_out[1] + 0.6 × out_e1_t1 + 0.4 × out_e3_t1
Token 2 final = shared_out[2] + 0.5 × out_e0_t2 + 0.5 × out_e2_t2
Token 3 final = shared_out[3] + 0.8 × out_e3_t3 + 0.2 × out_e1_t3
```

---

## Shape Flow

```text
Input x
  (batch, seq, hidden_size)
         │
         ├──── Router ──────────────────────────────────────────
         │       │                                              │
         │  routing_weights   (B, S, top_k)                    │
         │  selected_experts  (B, S, top_k)                    │
         │       │                                             │
         │  flatten: (num_tokens, hidden_size)                 │
         │       │                                             │
         │  For each of 128 experts:                           │
         │    gather assigned tokens                           │
         │    run MLP                                          │
         │    scatter back with weight                         │
         │       │                                             │
         │  routed_output (num_tokens, hidden_size)            │
         │  reshape → (B, S, hidden_size)                      │
         │                              ┌──────────────────────┘
         │                              │
         │                     SharedExpert(x)
         │                              │
         │                    (B, S, hidden_size)
         │                              │
         └─────────── add ──────────────┘
                        │
               output (B, S, hidden_size)
```

---

## Qwen3-235B MoE Config

```text
num_experts           = 128
num_experts_per_tok   = 8
num_shared_experts    = 1
moe_intermediate_size = 1536   (each expert: hidden 7168 → 1536 → 7168)

Active parameters per token:
  8 routed experts:   8 × 33M = 264M
  1 shared expert:    1 × 33M =  33M
  ─────────────────────────────────
  FFN total active:             297M

Total FFN parameters (all experts):
  128 experts:   128 × 33M = 4,224M
    1 shared:      1 × 33M =    33M
  ─────────────────────────────────────
  Total:                      4,257M ≈ 4.3B

Despite 4.3B parameters in FFN, only 297M are computed per token.
```

---

## Why Not Just Use a Bigger Dense MLP?

```text
Dense MLP with same active compute (297M FFN params):
  intermediate_size ≈ 297M / (2 × 7168) ≈ 20,000   (gate + up)
  Every token uses the same 297M params.
  Model capacity = 297M FFN params.

MoE with same active compute:
  128 experts × 33M = 4.3B total params
  Only 297M active per token.
  Model capacity = 4.3B FFN params → 14× more capacity at same compute.
```

MoE separates model capacity (total parameters) from compute cost (active parameters per token).
