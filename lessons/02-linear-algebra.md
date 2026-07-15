# Lesson 02 — Linear Algebra: Vectors, Matrices, Transformations

## Goal
Build the linear algebra intuition required to understand every ML algorithm.
You don't need to memorize proofs — you need to see *what these operations mean*.

## Prerequisites
Lesson 01 — The ML Mindset

## After This Lesson You Will Be Able To
- Understand vectors as both arrows and data points
- Multiply matrices and know what it means geometrically
- Explain what dot products, norms, and transposes are used for
- Read ML code that uses numpy and understand what every line is computing

---

## Why Linear Algebra?

Every ML algorithm manipulates numbers in bulk.
A dataset of 10,000 houses with 20 features each is:
- 10,000 rows × 20 columns = 200,000 numbers
- Represented as a matrix: shape (10000, 20)

You can't loop over 200,000 numbers in Python — too slow.
Linear algebra gives you operations that work on entire matrices at once,
running on optimized CPU/GPU hardware.

**ML code without linear algebra = slow, unreadable, impossible to reason about.**
**ML code with linear algebra = fast, concise, the way every paper is written.**

---

## Scalars, Vectors, Matrices, Tensors

```
SCALAR     — a single number
             x = 5.2

VECTOR     — a list of numbers (1D array)
             x = [1.2, 3.4, 5.6]      # 3 features for one house
             shape: (3,)

MATRIX     — a grid of numbers (2D array)
             X = [[1.2, 3.4, 5.6],    # house 1
                  [2.1, 4.0, 1.9],    # house 2
                  [3.3, 2.2, 8.1]]    # house 3
             shape: (3, 3) = 3 rows, 3 columns

TENSOR     — an N-dimensional array
             A color image: shape (224, 224, 3)  # height, width, RGB
             A batch of images: shape (32, 224, 224, 3)
```

In ML code, you will mostly work with matrices and tensors.
**Shape** is the most important thing to track.

```python
import numpy as np

x = np.array([1.2, 3.4, 5.6])
print(x.shape)   # (3,)  — 3-element vector

X = np.array([[1.2, 3.4, 5.6],
              [2.1, 4.0, 1.9]])
print(X.shape)   # (2, 3)  — 2 rows, 3 columns
```

---

## Vectors — Two Ways to Think About Them

### As a Point in Space
A vector [3, 4] is a point in 2D space. x=3, y=4.

```
y
|
4 ·  ← [3, 4]
|
|
+----3---→ x
```

A house with features [1500 sqft, 3 bedrooms, 15 years old] is a point in 3D space.
A document with 50,000 word counts is a point in 50,000-dimensional space.
**Every data point is a vector. Every vector is a point in space.**

### Where Vectors Actually Show Up in ML Systems

This isn't a metaphor you'll use once and forget — it's the literal data structure
underneath every model you'll build:

```
FEATURE VECTOR   — one row of your dataset
                   [1500, 3, 15]  →  one house, three numbers describing it

WEIGHT VECTOR    — the model's learned "opinion" about each feature
                   [187.4, 45213, -1200]  →  "$187 per sqft, $45k per bedroom, -$1200 per year of age"

EMBEDDING VECTOR — a word, image, or user compressed into a point in space
                   "king" → [0.21, -0.88, 0.43, ...]  (300–4096 numbers, depending on the model)
                   Words/images with similar meaning end up as NEARBY points.

GRADIENT VECTOR  — one number per weight, telling you how to adjust it
                   [∂L/∂w1, ∂L/∂w2, ∂L/∂w3]  →  covered in Lesson 03

ACTIVATION VECTOR — what a neural network "sees" at each layer
                   layer_output = [2.1, 0.0, 0.9, 4.4, ...]  →  covered in Lesson 12
```

Once you see this, a huge amount of ML jargon collapses into one idea: **most of
machine learning is manipulating vectors of numbers with linear algebra, over and
over, at every layer.** "Embedding a word" and "extracting features from a house
listing" are the same operation: turning something real into a vector.

### As a Direction and Magnitude
A vector also has:
- **Direction** — which way it points
- **Magnitude (norm)** — how long it is

```python
v = np.array([3, 4])

# Magnitude (L2 norm) — the length of the vector
magnitude = np.linalg.norm(v)   # √(3² + 4²) = √25 = 5.0

# Unit vector — same direction, length = 1
unit_v = v / magnitude          # [0.6, 0.8]
```

**L2 norm** = Euclidean distance from origin. Used constantly in ML.
**Unit vector** = normalize to direction only. Used in cosine similarity, embeddings.

---

## The Dot Product — The Core Operation of ML

The dot product of two vectors multiplies corresponding elements and sums them.

```python
a = np.array([2, 3, 4])
b = np.array([1, 5, 2])

dot = np.dot(a, b)    # 2×1 + 3×5 + 4×2 = 2 + 15 + 8 = 25
```

### What Does the Dot Product Mean?

**Geometric interpretation:** Dot product measures how much two vectors
point in the same direction.

```
a · b = |a| × |b| × cos(θ)   where θ is the angle between them

a · b > 0   → vectors point roughly the same direction
a · b = 0   → vectors are perpendicular (orthogonal)
a · b < 0   → vectors point in opposite directions
```

### Why This Matters for ML

A linear model's prediction is literally a dot product:

```python
features = np.array([1500, 3, 15])        # house features
weights  = np.array([200, 50000, -1000])  # learned parameters

prediction = np.dot(weights, features)
# = 200×1500 + 50000×3 + -1000×15
# = 300,000 + 150,000 - 15,000
# = $435,000
```

**A neural network is thousands of dot products, composed together.**
Understanding the dot product = understanding the core computation of all of ML.

---

## Matrix Multiplication

Matrix multiplication: each element of the result is a dot product.

```
A (m×k) @ B (k×n) = C (m×n)

The inner dimensions must match: k = k
The outer dimensions become the result: m×n
```

```python
A = np.array([[1, 2],
              [3, 4]])   # shape (2, 2)

B = np.array([[5, 6],
              [7, 8]])   # shape (2, 2)

C = A @ B    # shape (2, 2)
# C[0,0] = dot([1,2], [5,7]) = 5 + 14 = 19
# C[0,1] = dot([1,2], [6,8]) = 6 + 16 = 22
# C[1,0] = dot([3,4], [5,7]) = 15 + 28 = 43
# C[1,1] = dot([3,4], [6,8]) = 18 + 32 = 50
```

### The Key Use in ML — Batch Prediction

Instead of predicting one house at a time:

```python
# Predict for 1000 houses at once (NOT a loop)
X = np.random.randn(1000, 20)   # 1000 houses, 20 features each
w = np.random.randn(20)         # learned weights

# Matrix multiply: (1000×20) @ (20,) = (1000,)
predictions = X @ w             # 1000 predictions in one operation

# This runs on GPU hardware in microseconds.
# A Python for-loop over 1000 samples would be 100x slower.
```

**Matrix multiplication = batch prediction. Every forward pass in a neural network
is fundamentally matrix multiplication.**

### Watch a Tiny Neural Network Forward Pass, By Hand

This is the single most important bridge from "linear algebra" to "neural network."
A 2-input, 2-hidden-unit, 1-output network is *nothing but* two matrix multiplications
with a non-linearity squeezed between them.

```python
import numpy as np

x = np.array([1.0, 2.0])              # one sample, 2 features, shape (2,)

W1 = np.array([[0.5, -0.3],           # hidden layer weights, shape (2, 2)
               [0.8,  0.1]])
b1 = np.array([0.0, 0.0])             # hidden layer bias, shape (2,)

# LAYER 1: linear step (matrix @ vector) + bias
z1 = W1 @ x + b1                      # [0.5*1 + -0.3*2, 0.8*1 + 0.1*2] = [-0.1, 1.0]

# non-linearity (ReLU): negative values become 0
h1 = np.maximum(0, z1)                # [0.0, 1.0]   ← this is what makes it a "neural" net

W2 = np.array([0.4, -0.6])            # output layer weights, shape (2,)
b2 = 0.1

# LAYER 2: another dot product
y_pred = np.dot(W2, h1) + b2          # 0.4*0.0 + -0.6*1.0 + 0.1 = -0.5

print("hidden activations:", h1)      # [0.0, 1.0]
print("prediction:", y_pred)          # -0.5
```

That's it. That's a forward pass. "Deep learning" just stacks more of this:
`x → (W,b) → non-linearity → (W,b) → non-linearity → ... → prediction`.
A 175-billion-parameter model does exactly this, thousands of times per second,
just with much bigger matrices. **There is no hidden magic step — it's dot products,
matrix multiplies, and a non-linearity, repeated.**

> **Common misconception:** the dot product isn't an abstract "multiply and add."
> In an ML model it's a **weighted vote** — each feature casts a vote (its value),
> scaled by how much the model has learned to trust that feature (its weight), and
> the votes are summed. `np.dot(weights, features)` *is* "how much does the evidence
> add up to."

---

## The Transpose

Transpose flips a matrix: rows become columns, columns become rows.

```python
A = np.array([[1, 2, 3],
              [4, 5, 6]])   # shape (2, 3)

A.T                          # shape (3, 2)
# [[1, 4],
#  [2, 5],
#  [3, 6]]
```

Used constantly to fix shape mismatches in matrix multiplication:

```python
X = np.array([[1, 2],  # shape (3, 2)
              [3, 4],
              [5, 6]])

# X @ X doesn't work: (3,2) @ (3,2) — inner dims 2 ≠ 3
# X.T @ X works:      (2,3) @ (3,2) = (2,2) ✅
result = X.T @ X
```

---

## Element-wise Operations vs Matrix Operations

Don't confuse them:

```python
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

A * B    # Element-wise: [[1×5, 2×6], [3×7, 4×8]] = [[5,12],[21,32]]
A @ B    # Matrix multiply: [[19,22],[43,50]]  (dot products)
```

In ML code:
- `*` = element-wise (broadcast rules apply)
- `@` or `np.dot()` = matrix multiplication

---

## Broadcasting — Numpy's Superpower

Broadcasting lets you operate on arrays of different shapes:

```python
X = np.array([[1, 2, 3],
              [4, 5, 6],
              [7, 8, 9]])   # shape (3, 3)

mean = np.array([2, 5, 8])  # shape (3,) — per-column means

X - mean   # Subtracts mean from each row automatically
# [[1-2, 2-5, 3-8],
#  [4-2, 5-5, 6-8],
#  [7-2, 8-5, 9-8]]
# = [[-1, -3, -5],
#    [ 2,  0, -2],
#    [ 5,  3,  1]]
```

**Feature normalization** (subtracting mean, dividing by std) uses exactly this.
No loops needed.

---

## Shape Tracking — The Most Important Skill

When ML code breaks, 90% of the time it's a shape mismatch.
Develop the habit of tracking shapes:

```python
# Read this like reading type annotations
X = np.random.randn(32, 784)     # (batch_size=32, features=784)
W1 = np.random.randn(784, 256)   # (in_features=784, out_features=256)
b1 = np.random.randn(256)        # (out_features=256)

h = X @ W1 + b1                  # (32, 784) @ (784, 256) = (32, 256)  ✅
                                  # + b1 broadcasts: (32, 256) + (256,) = (32, 256)
```

Always know the shape of every array. Print `.shape` when confused.

---

## NumPy Operations You'll Use Every Day

```python
import numpy as np

# Creation
a = np.zeros((3, 4))           # all zeros, shape (3,4)
b = np.ones((3, 4))            # all ones
c = np.random.randn(3, 4)      # standard normal distribution
d = np.arange(10)              # [0,1,2,3,4,5,6,7,8,9]

# Operations
np.dot(a, b)   or   a @ b      # dot product / matrix multiply
np.sum(a)                       # sum all elements
np.sum(a, axis=0)               # sum along rows (result has shape (4,))
np.sum(a, axis=1)               # sum along columns (result has shape (3,))
np.mean(a)                      # mean of all elements
np.std(a)                       # standard deviation
np.max(a, axis=1)               # max per row
np.argmax(a, axis=1)            # index of max per row

# Reshaping
a.reshape(6, 2)                 # change shape, same data
a.flatten()                     # to 1D
a.T                             # transpose

# Boolean indexing
mask = a > 0                    # boolean array
a[mask]                         # select elements where True
```

---

## Summary

- Scalar → Vector → Matrix → Tensor: increasing dimensions
- Vectors aren't abstract — they're features, weights, embeddings, gradients, and activations, all in the same numerical form
- Dot product = multiply element-wise, sum = the core operation of linear models
- Matrix multiply = batch dot products = how neural networks compute
- A neural network forward pass is just alternating matrix multiplies and non-linearities — no hidden magic
- Shape tracking is the most important debugging skill
- Broadcasting removes the need for explicit loops

---

## Check Your Understanding — Q&A

### Q1. You have a dataset: 500 samples, 30 features. What is the shape of the matrix?

**Answer:** (500, 30). Convention: rows = samples, columns = features.
This matrix has 500 × 30 = 15,000 numbers.

---

### Q2. You want to multiply weight matrix W (784, 256) by input X (32, 784). In what order?

**Answer:** X @ W — shape (32, 784) @ (784, 256) = (32, 256).
Inner dimensions must match: 784 = 784. ✅
Result: 32 predictions, each with 256 values.

If you tried W @ X: (784, 256) @ (32, 784) — inner dims 256 ≠ 32. ❌ Crash.

---

### Q3. What does a dot product of zero between two vectors mean geometrically?

**Answer:** The vectors are orthogonal — perpendicular, pointing in completely
different directions. They share no common "direction". In ML, orthogonal
features are uncorrelated. In embeddings, dot product near zero means
the two items are semantically unrelated.

---

### Q4. Why does np.dot(X, w) run faster than a Python for-loop over rows of X?

**Answer:** NumPy dispatches to optimized C/FORTRAN code (BLAS) which uses
SIMD CPU instructions to process multiple elements simultaneously. A Python
for-loop has interpreter overhead on every iteration. For a matrix of 10,000×20,
NumPy is typically 100–1000× faster than a Python loop.

---

## Hands-On Practice Tasks

### Task 1 — Shape Tracking Drill (The #1 Debugging Skill)

```python
import numpy as np

# Before running each line, PREDICT the output shape. Then run and check.

a = np.random.randn(5, 3)
b = np.random.randn(3, 4)
c = np.random.randn(5)
d = np.random.randn(4)

# Predict shape before running:
print("a @ b shape:", (a @ b).shape)              # ?
print("a.T shape:", a.T.shape)                     # ?
print("a.T @ a shape:", (a.T @ a).shape)           # ?
print("np.sum(a, axis=0) shape:", np.sum(a, axis=0).shape)  # ?
print("np.sum(a, axis=1) shape:", np.sum(a, axis=1).shape)  # ?

# Broadcasting drill
X = np.random.randn(100, 5)    # 100 samples, 5 features
mean = X.mean(axis=0)          # per-feature mean
std  = X.std(axis=0)           # per-feature std
X_normalized = (X - mean) / std
print("X_normalized mean (should be ~0):", X_normalized.mean(axis=0).round(10))
print("X_normalized std  (should be ~1):", X_normalized.std(axis=0).round(10))
```

---

### Task 2 — Implement Linear Regression Using Only Matrix Operations

```python
import numpy as np

# Generate data: y = 3*x1 + 2*x2 + 1 + noise
np.random.seed(42)
n = 1000
X = np.random.randn(n, 2)
y = 3 * X[:, 0] + 2 * X[:, 1] + 1 + np.random.randn(n) * 0.5

# Add bias column (column of 1s)
X_with_bias = np.column_stack([np.ones(n), X])  # shape (1000, 3)

# THE NORMAL EQUATION — closed-form solution to linear regression
# w* = (X^T X)^{-1} X^T y
# This gives you the exact best-fit weights

w = np.linalg.inv(X_with_bias.T @ X_with_bias) @ X_with_bias.T @ y
print(f"Learned: bias={w[0]:.4f}, w1={w[1]:.4f}, w2={w[2]:.4f}")
print(f"True:    bias=1.0000,    w1=3.0000, w2=2.0000")

# Verify by computing predictions and residuals
y_pred = X_with_bias @ w
residuals = y - y_pred
print(f"\nMean residual (should be ~0): {residuals.mean():.6f}")
print(f"RMSE: {np.sqrt(np.mean(residuals**2)):.4f}")

# CHALLENGE: what happens if you have 2 features that are perfectly correlated?
# Try: X = np.column_stack([X[:, 0], X[:, 0]])  # duplicate column
# What error do you get? Why? (Hint: X^T X becomes singular)
```

---

### Task 3 — Cosine Similarity: The Foundation of Semantic Search

```python
import numpy as np

def cosine_similarity(a, b):
    """Compute cosine similarity between two vectors."""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# Demonstrate that cosine similarity measures semantic closeness
# (using random vectors as stand-ins for word embeddings)
np.random.seed(42)

# Simulate embeddings: "cat" and "dog" are close, "car" is far
cat = np.random.randn(100)
dog = cat + np.random.randn(100) * 0.3      # similar to cat (small noise)
car = np.random.randn(100)                   # unrelated, random

cat = cat / np.linalg.norm(cat)   # normalize to unit vectors
dog = dog / np.linalg.norm(dog)
car = car / np.linalg.norm(car)

print(f"cos_sim(cat, dog): {cosine_similarity(cat, dog):.4f}")  # should be high (~0.9)
print(f"cos_sim(cat, car): {cosine_similarity(cat, car):.4f}")  # should be low (~0.0)

# For NORMALIZED vectors: cosine similarity = dot product (faster!)
print(f"dot(cat, dog) == cos_sim(cat, dog): {np.allclose(np.dot(cat, dog), cosine_similarity(cat, dog))}")

# CHALLENGE: implement batch cosine similarity (all pairs at once using matrix multiply)
# Given matrix of embeddings E (n_items × d), compute the full n×n similarity matrix
E = np.random.randn(10, 100)
E = E / np.linalg.norm(E, axis=1, keepdims=True)   # normalize each row
similarity_matrix = E @ E.T    # (10, 10) — this is how vector databases work internally
print(f"\nSimilarity matrix shape: {similarity_matrix.shape}")
print(f"Diagonal (self-similarity, should be ~1.0): {similarity_matrix.diagonal().round(4)}")
```

---

### Task 4 — Speed Comparison: NumPy vs Python Loops

```python
import numpy as np
import time

n, d = 10000, 100
X = np.random.randn(n, d)
w = np.random.randn(d)

# Method 1: Python for-loop
start = time.time()
preds_loop = []
for i in range(n):
    dot = sum(X[i, j] * w[j] for j in range(d))
    preds_loop.append(dot)
loop_time = time.time() - start
print(f"Python loop:  {loop_time*1000:.1f}ms")

# Method 2: NumPy matrix multiply
start = time.time()
for _ in range(10):   # run 10 times for stable timing
    preds_numpy = X @ w
numpy_time = (time.time() - start) / 10
print(f"NumPy (X @ w): {numpy_time*1000:.2f}ms")
print(f"Speedup: {loop_time/numpy_time:.0f}x faster")

# Verify same result
print(f"Results match: {np.allclose(preds_loop, preds_numpy)}")

# INSIGHT: This is why PyTorch/TensorFlow work at all.
# Training on 1M examples with 500 features would be unusable with Python loops.
# NumPy/BLAS gives you C-speed computation from Python.
```

---

## What Top 1% Engineers Know

**1. Shape errors are the most common bug in ML code.**
Before debugging anything else, print `.shape` on every tensor. A shape mismatch tells
you exactly where the bug is. Senior engineers do this automatically — it's not cheating.

**2. Transposing to fix shapes is a red flag.**
If you're constantly adding `.T` and `.reshape()` to make shapes match, you probably
don't understand what operation you actually want. Stop, think about what the shapes
SHOULD be at each step, then write the code to produce those shapes.

**3. The dot product is the primitive operation of all of ML.**
Linear regression = dot product. Neural network layer = batched dot product. Attention = dot products.
Cosine similarity = normalized dot product. Every model is ultimately dot products composed
with non-linearities. If you deeply understand the dot product, you understand all of ML.

