# RoPE Visual Mathematical Walkthrough

## What Problem Does RoPE Solve?

Attention computes dot products between tokens. But dot products have no sense of order.

```text
Sentence: ["I", "love", "AI"]

Without position encoding:
  attention("I", "love") = attention("love", "I")   ← same score regardless of order
```

We need a way to inject position so that:

```text
token at position 0 looks different from token at position 5
even if they have the same embedding vector
```

---

## Why RoPE Over Other Position Encodings?

```text
Absolute Position Encoding (original Transformer)
  → adds a fixed vector to each token
  → position info mixed into token content
  → does not generalize beyond training length

RoPE — Rotary Position Embedding
  → rotates Q and K vectors by an angle based on position
  → relative position between tokens emerges naturally from Q·K dot product
  → generalizes better to longer sequences
  → used in: LLaMA, Mistral, Qwen, Gemma, GPT-NeoX
```

Core insight:

```text
Instead of asking "what position am I at?"
RoPE makes attention ask "how far apart are we?"

This relative distance is built into the rotation math automatically.
```

---

## The Core Idea — Rotation in 2D

Take a 2D vector and rotate it by angle θ:

$$
\begin{bmatrix} x_1' \\ x_2' \end{bmatrix}
=
\begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix}
\begin{bmatrix} x_1 \\ x_2 \end{bmatrix}
$$

Expanded:

$$
x_1' = x_1 \cos\theta - x_2 \sin\theta
$$

$$
x_2' = x_1 \sin\theta + x_2 \cos\theta
$$

RoPE applies this rotation to every consecutive pair in the head vector.

---

## RoPE Formula

For a token at position $m$, rotate query vector $q$ and key vector $k$:

$$
\tilde{q}_m = q_m \cdot e^{im\theta}
$$

$$
\tilde{k}_n = k_n \cdot e^{in\theta}
$$

When you compute the dot product:

$$
\tilde{q}_m \cdot \tilde{k}_n = q_m \cdot k_n \cdot e^{i(m-n)\theta}
$$

The phase factor depends only on the **relative distance** $(m - n)$, not absolute positions.

---

## Frequency — How Each Pair Gets a Different Rotation Speed

The head vector of size $d_{head}$ is split into $d_{head}/2$ pairs.

Each pair $i$ gets its own base frequency:

$$
\theta_i = \frac{1}{\text{base}^{\,2i \,/\, d_{head}}}
\quad \text{for } i = 0, 1, 2, \ldots, \frac{d_{head}}{2} - 1
$$

The angle applied to pair $i$ at position $m$:

$$
\phi_{m,i} = m \cdot \theta_i
$$

```text
base = 1,000,000   (Qwen3)
d_head = 128

i=0  → θ = 1 / 1000000^(0/128)  = 1.000000   (highest freq, changes fast)
i=1  → θ = 1 / 1000000^(2/128)  = 0.794328
i=2  → θ = 1 / 1000000^(4/128)  = 0.630957
...
i=63 → θ = 1 / 1000000^(126/128) = 0.000002  (lowest freq, changes slow)
```

Intuition:

```text
Low  i pairs → rotate fast → encode fine-grained local position
High i pairs → rotate slow → encode coarse long-range position
```

---

## Step-by-Step Example

### Setup

```text
d_head = 4        (tiny, for easy math)
base   = 10000
seq_len = 3       (positions 0, 1, 2)
```

### Step 1 — Compute Base Frequencies

$$
\theta_i = \frac{1}{10000^{\,2i/4}}
\quad \text{for } i = 0, 1
$$

$$
\theta_0 = \frac{1}{10000^{0/4}} = \frac{1}{1} = 1.0
$$

$$
\theta_1 = \frac{1}{10000^{2/4}} = \frac{1}{100} = 0.01
$$

Frequencies vector:

$$
\theta = [1.0,\ 0.01]
$$

---

### Step 2 — Build Angle Table

Multiply each position by each frequency:

$$
\phi_{m,i} = m \cdot \theta_i
$$

```text
positions = [0, 1, 2]
freqs     = [1.0, 0.01]
```

Outer product → angle table of shape (seq_len, d_head/2):

$$
\Phi =
\begin{bmatrix}
0 \times 1.0 & 0 \times 0.01 \\
1 \times 1.0 & 1 \times 0.01 \\
2 \times 1.0 & 2 \times 0.01
\end{bmatrix}
=
\begin{bmatrix}
0.00 & 0.00 \\
1.00 & 0.01 \\
2.00 & 0.02
\end{bmatrix}
$$

Shape:

```text
(seq_len, d_head/2)  =  (3, 2)
```

---

### Step 3 — Compute cos and sin Tables

$$
\cos(\Phi) =
\begin{bmatrix}
1.000 & 1.000 \\
0.540 & 0.9999 \\
-0.416 & 0.9998
\end{bmatrix}

\quad

\sin(\Phi) =
\begin{bmatrix}
0.000 & 0.000 \\
0.841 & 0.00999 \\
0.909 & 0.01999
\end{bmatrix}
$$

These are precomputed once and cached. Shape stays:

```text
(seq_len, d_head/2)  =  (3, 2)
```

---

### Step 4 — Expand to Full Head Dim

Repeat each cos/sin value twice so it aligns with the full vector:

```text
Before expand (d_head/2 = 2 values):
  cos row 1 → [0.540,  0.9999]

After expand  (d_head = 4 values):
  cos row 1 → [0.540,  0.9999,  0.540,  0.9999]
```

Shape after expand:

```text
(seq_len, d_head)  =  (3, 4)
```

This is done so that each pair (x1, x2) shares the same cos/sin values.

---

### Step 5 — The rotate_half Trick

Full rotation matrix multiply would be expensive. Instead use this identity:

$$
\begin{bmatrix} x_1 \cos\phi - x_2 \sin\phi \\ x_2 \cos\phi + x_1 \sin\phi \end{bmatrix}
=
x \cdot \cos\phi + \text{rotate\_half}(x) \cdot \sin\phi
$$

Where rotate_half rearranges the vector:

```text
x            = [x1,  x2,  x3,  x4]
rotate_half  = [-x2, x1, -x4, x3]

(swap each pair, negate the first of each pair)
```

So for d_head=4, pairs are (x1,x2) and (x3,x4):

```text
Original:     [x1,   x2,   x3,   x4]
rotate_half:  [-x2,  x1,  -x4,  x3]
```

Final rotation applied to a vector:

$$
\tilde{x} = x \odot \cos\Phi + \text{rotate\_half}(x) \odot \sin\Phi
$$

---

### Step 6 — Apply to a Real Token

Token at position $m=1$, query vector:

$$
q = [0.5,\ 1.0,\ -0.3,\ 0.8]
$$

cos and sin at position 1:

$$
\cos = [0.540,\ 0.9999,\ 0.540,\ 0.9999]
$$

$$
\sin = [0.841,\ 0.00999,\ 0.841,\ 0.00999]
$$

rotate_half of q:

$$
\text{rotate\_half}(q) = [-1.0,\ 0.5,\ -0.8,\ -0.3]
$$

Apply rotation:

$$
\tilde{q} = q \odot \cos + \text{rotate\_half}(q) \odot \sin
$$

$$
\tilde{q}_1 = (0.5)(0.540) + (-1.0)(0.841) = 0.270 - 0.841 = -0.571
$$

$$
\tilde{q}_2 = (1.0)(0.9999) + (0.5)(0.00999) = 0.9999 + 0.004995 = 1.005
$$

$$
\tilde{q}_3 = (-0.3)(0.540) + (-0.8)(0.841) = -0.162 - 0.673 = -0.835
$$

$$
\tilde{q}_4 = (0.8)(0.9999) + (-0.3)(0.00999) = 0.7999 - 0.002997 = 0.797
$$

Rotated query at position 1:

$$
\tilde{q} = [-0.571,\ 1.005,\ -0.835,\ 0.797]
$$

---

## What Gets Rotated, What Doesn't

```text
Q  → rotated   ✓   (position-aware)
K  → rotated   ✓   (position-aware)
V  → NOT rotated   (values carry content, not position)
```

Why only Q and K?

```text
Attention score = Q · K^T
The rotation cancels to give relative distance in the score.
V is just a weighted sum — no position math needed there.
```

---

## Tensor Shape Flow

### Input

```text
x.shape = (batch, seq_len, num_heads, head_dim)
           B       S         H          D
```

---

### Frequencies

```text
freqs = 1 / base^(2i / d_head)

freqs.shape = (d_head / 2,)
```

---

### Angle Table (outer product)

```text
positions = [0, 1, 2, ..., seq_len-1]    shape: (S,)
freqs                                     shape: (D/2,)

angles = outer(positions, freqs)          shape: (S, D/2)
```

---

### cos / sin Tables

```text
cos_table = cos(angles)    shape: (S, D/2)
sin_table = sin(angles)    shape: (S, D/2)
```

Expanded to full head dim:

```text
cos_table → (S, D)    (each value repeated for the pair)
sin_table → (S, D)
```

Stored as buffers — precomputed, not trained.

---

### During Forward Pass

```text
cos_table sliced to current seq:  (S, D)
sin_table sliced to current seq:  (S, D)

Reshaped to broadcast over batch and heads:
  (1, S, 1, D)   or   (S, D)   depending on implementation

q.shape = (B, S, H, D)
k.shape = (B, S, H, D)

q_rotated = q * cos + rotate_half(q) * sin    shape: (B, S, H, D)
k_rotated = k * cos + rotate_half(k) * sin    shape: (B, S, H, D)
```

---

## Visual: How Rotation Encodes Relative Distance

Two tokens at positions $m$ and $n$, after rotation:

```text
q at position m → rotated by angle (m · θ)
k at position n → rotated by angle (n · θ)

Dot product:
  q_rotated · k_rotated
  = q · k · cos((m-n) · θ)   ← only depends on (m-n)
```

Visualized:

```text
Position 0  →  angle 0°      →  no rotation
Position 1  →  angle 57°     →  slight rotation
Position 5  →  angle 286°    →  more rotation
Position 10 →  angle 572°    →  even more rotation

(for pair i=0 with θ=1.0, in degrees)
```

Tokens far apart → larger angle difference → naturally lower dot product → attention decays with distance.

---

## Qwen3-235B Config Values

```text
hidden_size            = 7168
num_attention_heads    = 64
head_dim               = 7168 / 64 = 128
rope_theta (base)      = 1,000,000
max_position_embeddings = 32768
rope_scaling           = yarn style, factor=4 → supports up to 131072 tokens
```

cos/sin table size at max context:

```text
(max_position_embeddings, head_dim) = (32768, 128)
```

With YaRN scaling it extends to:

```text
(131072, 128)
```

---

## Precompute vs Runtime

```text
Precompute once (at model init):
  → compute all angles for all positions up to max_seq_len
  → compute cos and sin tables
  → store as buffers (not parameters — not trained)

Runtime (every forward pass):
  → slice cos/sin to current sequence length
  → apply rotate_half and multiply
```

This is efficient — the expensive trig ops happen once, not every forward pass.

---

## RoPE vs Other Position Encodings

```text
Sinusoidal (Vaswani 2017)
  → adds fixed sin/cos vectors to embeddings
  → mixes position into content permanently
  → cannot extrapolate beyond training length

Learned Absolute (BERT, GPT-2)
  → learns a position embedding table
  → fails completely beyond training length

ALiBi (Press 2021)
  → adds a linear bias to attention scores
  → relative, extrapolates reasonably
  → no rotation, simpler but less expressive

RoPE (Su 2021)
  → rotates Q and K in head space
  → relative distance falls out of the dot product math
  → extrapolates well, especially with YaRN scaling
  → now standard in most frontier LLMs
```

---

## Summary

```text
1. Split each head vector into (d_head/2) pairs
2. Assign each pair a frequency θ_i that decays with i
3. At position m, rotate pair i by angle (m · θ_i)
4. Apply to Q and K using the rotate_half identity
5. V is left unchanged
6. The dot product Q·K now encodes relative position automatically
```
