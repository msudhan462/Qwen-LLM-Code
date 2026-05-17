# Qwen3MoE Model — Visual Mathematical Walkthrough

## Full Model Architecture

```text
Input token IDs
  (batch, seq_len)   — integers, values in [0, vocab_size)
       │
  Embedding Table
  vocab_size × hidden_size = 151936 × 7168
       │
  Token Embeddings
  (batch, seq_len, hidden_size)
       │
  ┌────────────────────┐
  │  Decoder Layer 0   │ ← attention + MoE + residuals + RMSNorm
  └────────────────────┘
       │
  ┌────────────────────┐
  │  Decoder Layer 1   │
  └────────────────────┘
       │
      ...
       │
  ┌────────────────────┐
  │  Decoder Layer 93  │  (94 layers total)
  └────────────────────┘
       │
  Final RMSNorm
  (batch, seq_len, hidden_size)
       │
  LM Head (Linear: hidden_size → vocab_size)
  (batch, seq_len, vocab_size)
       │
  Logits — one score per vocabulary token per position
```

---

## Embedding Table

The model has no positional embedding table (RoPE handles position inside attention). The only embedding is the token embedding.

```text
nn.Embedding(vocab_size, hidden_size)
  vocab_size = 151936
  hidden_size = 7168

Table shape: (151936, 7168)
Parameters: 151936 × 7168 = 1,089,073,152 ≈ 1.1B

Each row is the embedding vector for one token in the vocabulary.
Input token ID 42 → look up row 42 → 7168-dimensional vector.
```

Lookup for a sequence:

```text
input_ids = [15, 382, 9, 7204]   (4 token IDs)

Embedding table lookup:
  row 15   → [0.12, -0.34, ..., 0.87]   ← 7168 values
  row 382  → [0.55,  0.21, ..., -0.43]
  row 9    → [-0.11, 0.67, ...,  0.02]
  row 7204 → [0.38, -0.15, ...,  0.91]

Output: (1, 4, 7168)
```

---

## Why No Positional Embedding Table?

```text
Original Transformer:
  token embedding + sinusoidal position embedding → input to layers

Qwen3:
  token embedding only → input to layers
  RoPE applied inside each attention layer (on Q and K)

Advantage:
  RoPE generalizes better to longer sequences than absolute position tables.
  The position table would need to cover every possible position (up to 131072).
  RoPE does this with a tiny cos/sin computation — no learned parameters for position.
```

---

## The 94 Decoder Layers

```text
Layer 0  input:  (B, S, 7168)   output: (B, S, 7168)  + aux_loss_0
Layer 1  input:  (B, S, 7168)   output: (B, S, 7168)  + aux_loss_1
...
Layer 93 input:  (B, S, 7168)   output: (B, S, 7168)  + aux_loss_93

Shape never changes across layers — input and output always (B, S, 7168).
Each layer refines the representation.
```

Hidden state evolution conceptually:

```text
After embedding:   raw token meaning, no context
After layer 0:     basic local context
After layer 10:    syntax-level understanding
After layer 50:    semantic relationships
After layer 93:    rich contextual representation ready for prediction
```

---

## Final RMSNorm

After all 94 layers, one final RMSNorm is applied before the LM head:

```text
Why?
  The last decoder layer outputs unnormalized hidden states.
  The LM head is a linear projection — it's sensitive to input scale.
  Final RMSNorm standardizes the scale before classification.

Weight shape: (7168,)  — same as all other RMSNorms
```

---

## LM Head — Language Model Head

Linear projection from hidden_size → vocab_size:

$$
\text{logits} = h \cdot W_{lm} \quad W_{lm} \in \mathbb{R}^{7168 \times 151936}
$$

```text
Input:  (batch, seq_len, 7168)
Output: (batch, seq_len, 151936)

Each position produces 151936 scores — one per vocabulary token.
The highest score = the predicted next token at that position.
```

---

## Weight Tying

The LM head weight matrix is **tied** to the embedding table:

$$
W_{lm} = W_{embed}^T
$$

```text
Embedding table: (151936, 7168)   — maps token_id → vector
LM head:         (7168, 151936)   — maps vector → token scores

They share the same 1.1B parameters.
```

Why tie weights?

```text
Intuition:
  The embedding table maps "token ID 42" to a vector that means "token 42".
  The LM head should score "is the next token 42?" using the same representation.
  Both operations are inverses — tying weights enforces this consistency.

Practical benefit:
  Saves 1.1B parameters.
  Often improves perplexity slightly.
  Standard in most modern LLMs.
```

---

## Auxiliary Loss Aggregation

All 94 decoder layers return a per-layer aux_loss. The model sums them:

$$
\mathcal{L}_{aux}^{total} = \sum_{l=0}^{93} \mathcal{L}_{aux}^{(l)}
$$

Training loss:

$$
\mathcal{L}_{total} = \mathcal{L}_{CE} + \mathcal{L}_{aux}^{total}
$$

Where $\mathcal{L}_{CE}$ is the cross-entropy next-token prediction loss.

---

## Full Shape Flow

```text
input_ids: (B, S)                     — token IDs, integers

embed:     (B, S, 7168)               — token embeddings

layer 0:   (B, S, 7168) → (B, S, 7168)   aux_loss_0
layer 1:   (B, S, 7168) → (B, S, 7168)   aux_loss_1
...
layer 93:  (B, S, 7168) → (B, S, 7168)   aux_loss_93

norm:      (B, S, 7168)               — final RMSNorm

logits:    (B, S, 151936)             — one score per vocab token per position
```

---

## Qwen3-235B Parameter Count

```text
Embedding table:         151936 × 7168 =   1.1B
94 decoder layers:
  Attention per layer:               124.8M
  MoE experts per layer (128+1):   4,257M
  RMSNorms per layer:                  0.01M
  Per layer total:                  4,382M
  × 94 layers:                     412B   (mostly inactive MoE weights)

Final RMSNorm:                         0.007M
LM Head:                    tied — 0 extra params

Active parameters per token:
  Embedding lookup:              0 (just indexing)
  Per layer attention:         124.8M
  Per layer active MoE:        297M   (8+1 experts)
  × 94 layers:               39.8B active compute

Total stored parameters: ≈ 235B
Total active per token:  ≈ 22B   (the "A22B" in the model name)
```

The model name 235B-A22B means:
- 235B total parameters
- 22B active parameters per forward pass token
