# RMSNorm Visual Mathematical Walkthrough

## RMSNorm Formula

RMS computation:

$$
\mathrm{RMS}(x)=\sqrt{\frac{1}{d}\sum_{i=1}^{d}x_i^2+\epsilon}
$$

Normalization:

$$
y_i=\frac{x_i}{\mathrm{RMS}(x)}\cdot w_i
$$

Where:

* (d) = hidden dimension (`d_model`)
* (w_i) = learnable weight
* (\epsilon) = numerical stability constant

---

# Example Tensor

Assume tensor shape:

```text
(batch, seq, d_model)
```

```text
batch = 2
seq = 3
d_model = 4
```

Means:

* 2 batches
* each batch has 3 tokens (sequence length)
* each token represented by 4 features

Visual representation:

```text
(batch, seq, d_model)

(2, 3, 4)
```

Expanded:

```text
Batch 0
│
├── Token 0 → [1, 2, 3, 4]
├── Token 1 → [2, 4, 6, 8]
└── Token 2 → [1, 1, 1, 1]


Batch 1
│
├── Token 0 → [3, 6, 9, 12]
├── Token 1 → [5, 5, 5, 5]
└── Token 2 → [2, 1, 0, -1]
```

Tensor structure:

```text
[
  [
    [1, 2, 3, 4],
    [2, 4, 6, 8],
    [1, 1, 1, 1]
  ],

  [
    [3, 6, 9, 12],
    [5, 5, 5, 5],
    [2, 1, 0, -1]
  ]
]
```

Interpretation:

```text
2 batches total
└── each batch contains 3 tokens
    └── each token contains 4-dimensional embedding vector
```

Transformer interpretation:

```text
batch     → multiple training examples processed together
seq       → number of tokens in sentence
d_model   → embedding dimension / hidden size
```

Example as language tokens:

```text
Sentence 1:
["I", "love", "AI"]

Sentence 2:
["RMS", "Norm", "works"]
```

Embedded form:

```text
[
  [
    [1,2,3,4],     ← embedding for "I"
    [2,4,6,8],     ← embedding for "love"
    [1,1,1,1]      ← embedding for "AI"
  ],

  [
    [3,6,9,12],    ← embedding for "RMS"
    [5,5,5,5],     ← embedding for "Norm"
    [2,1,0,-1]     ← embedding for "works"
  ]
]
```

Shape hierarchy:

```text
Tensor
│
├── Batch dimension = 2
│
├── Sequence dimension = 3
│
└── Hidden dimension = 4
```


Example:

```text
batch = 2
seq = 3
d_model = 4
```

Input tensor:

$$
X =
\begin{bmatrix}
\begin{bmatrix}
\begin{bmatrix}
1 & 2 & 3 & 4 \
\end{bmatrix}
\begin{bmatrix}
2 & 4 & 6 & 8 \
\end{bmatrix}
\begin{bmatrix}
1 & 1 & 1 & 1
\end{bmatrix}
\end{bmatrix},
\begin{bmatrix}
\begin{bmatrix}
3 & 6 & 9 & 12 \
\end{bmatrix}
\begin{bmatrix}
5 & 5 & 5 & 5 \
\end{bmatrix}
\begin{bmatrix}
2 & 1 & 0 & -1
\end{bmatrix}
\end{bmatrix}
\end{bmatrix}
$$

Shape:

```text
(2, 3, 4)
```

---

# Step-by-Step RMSNorm Execution

Take one token vector:

$$
x = [1,2,3,4]
$$

Assume:

$$
\epsilon = 0
$$

---

## Step 1 — Square Elements

$$
x^2 = [1,4,9,16]
$$

---

## Step 2 — Mean of Squares

$$
\frac{1+4+9+16}{4}
$$
---
$$
\frac{30}{4}
=
7.5
$$

---

## Step 3 — Root Mean Square

$$
\mathrm{RMS}(x)
===============

\sqrt{7.5}
$$

$$
\mathrm{RMS}(x)
\approx 2.7386
$$

---

## Step 4 — Normalize

$$
\frac{x}{\mathrm{RMS}(x)}
=========================

\left[
\frac{1}{2.7386},
\frac{2}{2.7386},
\frac{3}{2.7386},
\frac{4}{2.7386}
\right]
$$

$$
\approx
[0.365,\ 0.730,\ 1.095,\ 1.461]
$$

---

## Step 5 — Apply Learnable Weight

Assume learnable weight:

$$
w = [1.0,\ 1.1,\ 0.9,\ 1.2]
$$

Elementwise multiplication:

$$
y =
[0.365,\ 0.730,\ 1.095,\ 1.461]
\odot
[1.0,\ 1.1,\ 0.9,\ 1.2]
$$

$$
y
\approx
[0.365,\ 0.803,\ 0.986,\ 1.753]
$$

---

# Visual Tensor Flow

## Input Tensor

```text
(batch, seq, d_model)

[
  [
    [1,2,3,4],
    [2,4,6,8],
    [1,1,1,1]
  ],

  [
    [3,6,9,12],
    [5,5,5,5],
    [2,1,0,-1]
  ]
]
```

---

## RMS Computation

RMS is computed only across the last dimension:

```text
For [1,2,3,4]     -> scalar RMS
For [2,4,6,8]     -> scalar RMS
For [1,1,1,1]     -> scalar RMS
For [3,6,9,12]    -> scalar RMS
...
```

Resulting RMS shape:

```text
(batch, seq, 1)
```

Example:

$$
\mathrm{RMS}(X)
===============

\begin{bmatrix}
\begin{bmatrix}
2.74 \
5.48 \
1.00
\end{bmatrix},
\begin{bmatrix}
8.22 \
5.00 \
1.22
\end{bmatrix}
\end{bmatrix}
$$

---

## Broadcasting Division

Broadcast division:

```text
(batch, seq, d_model)
/
(batch, seq, 1)
```

Broadcast expansion:

```text
[
  [
    [2.74,2.74,2.74,2.74],
    [5.48,5.48,5.48,5.48],
    ...
  ]
]
```

Normalized tensor:

```text
[
  [
    [0.365,0.730,1.095,1.461],
    ...
  ]
]
```

---

## Weight Multiplication

Learnable weight:

```text
weight.shape = (d_model,)
```

Example:

```text
[1.0, 1.1, 0.9, 1.2]
```

Broadcasted across all tokens independently.

---

# Shape Transformations

## Input

```text
X.shape = (B, S, D)
```

---

## Square

```text
X^2.shape = (B, S, D)
```

---

## Mean Across D

```python
mean(x^2, dim=-1, keepdim=True)
```

Shape:

```text
(B, S, 1)
```

---

## RMS

```text
sqrt(...)
```

Still:

```text
(B, S, 1)
```

---

## Normalize

```python
X / RMS
```

Broadcasting produces:

```text
(B, S, D)
```

---

## Multiply Weight

```python
normalized * weight
```

Final output shape:

```text
(B, S, D)
```

---

# RMSNorm vs LayerNorm

## LayerNorm

$$
\frac{x - \mu}{\sigma}
$$

Subtracts mean and divides by standard deviation.

---

## RMSNorm

$$
\frac{x}{\mathrm{RMS}(x)}
$$

Does not subtract mean.

---

# Why RMSNorm is Popular in LLMs

Advantages:

* Simpler computation
* Faster execution
* Lower memory overhead
* More efficient for large transformer models

Used heavily in:

* Llama models
* Mistral models
* Modern transformer architectures
