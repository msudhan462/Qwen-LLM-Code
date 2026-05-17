# Qwen3MoEForCausalLM — Visual Mathematical Walkthrough

## What is CausalLM?

CausalLM = the base model + a language model head for next-token prediction.

```text
Qwen3MoE (base model)
  └── hidden_states (B, S, 7168)
         │
      LM Head (linear: 7168 → 151936)
         │
      logits (B, S, 151936)
         │
      softmax → probabilities
         │
      argmax → predicted next token
```

"Causal" means the model is trained to predict the next token given all previous tokens — standard autoregressive language modeling.

---

## Weight Tying

The LM head shares weights with the embedding table:

```text
Embedding table: nn.Embedding(151936, 7168)
  shape: (151936, 7168)
  row i = embedding vector for token i

LM Head: nn.Linear(7168, 151936, bias=False)
  weight shape: (151936, 7168)   ← same parameters, transposed at multiply time
```

$$
\text{logits} = h \cdot W_{embed}^T
$$

Why this works:

```text
Embedding (token → vector):
  "token 42" → [0.3, -0.1, ..., 0.7]   (the meaning of token 42 as a vector)

LM Head (vector → token scores):
  hidden_state · W^T = dot product of hidden_state with each token's embedding
  High score for token i = hidden_state is close to token i's embedding vector

This is exactly right — "which token's embedding does my hidden state most resemble?"
Tying the weights makes both operations use the same token representations.
```

---

## Next-Token Prediction — How It Works

### Training

```text
Input:   ["The", "cat", "sat", "on"]     → token IDs [123, 456, 789, 101]
Target:  ["cat", "sat", "on",  "the"]    → token IDs [456, 789, 101, 112]
         (shifted by 1 — predict next token at each position)

logits shape: (1, 4, 151936)

Loss = CrossEntropy(logits[:, 0, :], target[0])
     + CrossEntropy(logits[:, 1, :], target[1])
     + CrossEntropy(logits[:, 2, :], target[2])
     + CrossEntropy(logits[:, 3, :], target[3])
```

The causal mask in attention ensures position $i$ only sees tokens $0..i$ — no future leakage.

### Inference (Greedy)

```text
Input: ["The", "cat", "sat"]
Logits at position 2 (last): 151936 scores
argmax → token ID 789 → "on"

Append "on", repeat with ["The", "cat", "sat", "on"] → predict next
```

---

## Full Shape Flow

```text
input_ids
  (B, S)
     │
  Qwen3MoE (base model)
     │
  hidden_states           (B, S, 7168)
  total_aux_loss          scalar
     │
  LM Head (linear, weight tied to embedding)
     │
  logits                  (B, S, 151936)
     │
  ┌──────────────────────────────────────┐
  │  Training:                           │
  │    shift logits and labels           │
  │    CrossEntropy(logits, labels)      │
  │    + total_aux_loss                  │
  │    = total training loss             │
  │                                      │
  │  Inference:                          │
  │    logits[:, -1, :]                  │
  │    softmax → sample or argmax        │
  │    → next token ID                   │
  └──────────────────────────────────────┘
```

---

## Loss Computation Detail

### Shift for Causal LM

```text
input_ids:  [t0,  t1,  t2,  t3,  t4]
                ↓    ↓    ↓    ↓
labels:     [t1,  t2,  t3,  t4,  -100]   (-100 = ignored by CrossEntropy)

logits[:, 0, :] should predict t1
logits[:, 1, :] should predict t2
...
logits[:, 3, :] should predict t4
logits[:, 4, :] — ignored (no target after last token)
```

### Total Training Loss

$$
\mathcal{L} = \mathcal{L}_{CE} + \mathcal{L}_{aux}
$$

$$
\mathcal{L}_{CE} = -\frac{1}{N} \sum_{i=1}^{N} \log P(\text{target}_i \mid \text{context}_i)
$$

$$
\mathcal{L}_{aux} = \sum_{l=0}^{93} \alpha \cdot n_{experts} \cdot \sum_{e} f_e^{(l)} \cdot P_e^{(l)}
$$

---

## Qwen3-235B CausalLM Summary

```text
Base model (Qwen3MoE):
  embed_tokens:        151936 × 7168 =   1.1B params
  94 decoder layers:                  ~234B params
  final norm:                            0.007M params

LM head:
  weight tied to embed_tokens → 0 extra params

Total:  ≈ 235B parameters
Active per token: ≈ 22B  (the A22B in the name)
```
