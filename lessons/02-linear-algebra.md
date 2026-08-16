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

## Deriving the Normal Equation From Scratch (Matrix Calculus)

Lesson 01 derived `b1 = Sxy/Sxx` for a single feature using ordinary calculus. Now we derive the
general multi-feature version, `b = (XᵀX)⁻¹Xᵀy`, using **matrix calculus** — and then verify by
hand that it reproduces the exact same numbers Lesson 01 got.

**The loss in matrix form.** With `X` shape `(n, d)` and target `y` shape `(n,)`, the squared-error
loss is:
```
L(b) = ||y - Xb||² = (y - Xb)ᵀ(y - Xb)
```

**Expand it** (using `(AB)ᵀ = BᵀAᵀ` and the fact that a scalar equals its own transpose, so
`yᵀXb = (yᵀXb)ᵀ = bᵀXᵀy`):
```
L(b) = yᵀy - yᵀXb - bᵀXᵀy + bᵀXᵀXb
     = yᵀy - 2bᵀXᵀy + bᵀXᵀXb                      (since yᵀXb = bᵀXᵀy, combine the two middle terms)
```

**Two matrix-calculus identities we need** (derived component-wise, not asserted):

*Identity 1:* `∇_b (cᵀb) = c`. Proof: `cᵀb = Σᵢ cᵢbᵢ`, so `∂/∂bₖ (Σᵢcᵢbᵢ) = cₖ`. Stack the partials
into a vector and you get exactly `c`.

*Identity 2:* for symmetric matrix `A`, `∇_b (bᵀAb) = 2Ab`. Proof: `bᵀAb = Σᵢ Σⱼ bᵢAᵢⱼbⱼ`, so
```
∂/∂bₖ (Σᵢ Σⱼ bᵢAᵢⱼbⱼ) = Σⱼ Aₖⱼbⱼ + Σᵢ bᵢAᵢₖ = (Ab)ₖ + (Aᵀb)ₖ = 2(Ab)ₖ    (since A = Aᵀ)
```
Stacking over all `k` gives `∇_b(bᵀAb) = 2Ab`.

**Apply both identities to L(b).** Here `c = 2Xᵀy` and `A = XᵀX` (which is always symmetric, since
`(XᵀX)ᵀ = XᵀXᵀᵀ = XᵀX`):
```
∇_b L(b) = -2Xᵀy + 2(XᵀX)b
```

**Set the gradient to zero** (necessary condition for a minimum of a convex quadratic — and `L` is
convex because `XᵀX` is always positive semi-definite):
```
-2Xᵀy + 2(XᵀX)b = 0
(XᵀX)b = Xᵀy
b = (XᵀX)⁻¹Xᵀy                    ← exists only if XᵀX is invertible
```

This is the full derivation of the line of code you just ran. **The single-feature formula from
Lesson 01 is the special case of this where `d=1`** — everything is consistent.

### Hand-Verifying the Matrix Form Against Lesson 01's Numbers

Take the exact same 4 houses (sqft only, with an intercept column) from Lesson 01:
```
X = [1, 1200]      y = [320]
    [1, 1800]          [480]
    [1,  900]          [210]
    [1, 1500]          [400]
```

**Step 1 — compute XᵀX (a 2×2 matrix):**
```
c0·c0 = 1+1+1+1 = 4
c0·c1 = 1200+1800+900+1500 = 5400
c1·c1 = 1200²+1800²+900²+1500² = 1,440,000+3,240,000+810,000+2,250,000 = 7,740,000

XᵀX = [4        5400   ]
      [5400     7,740,000]
```

**Step 2 — compute Xᵀy:**
```
c0·y = 320+480+210+400 = 1410
c1·y = 1200×320 + 1800×480 + 900×210 + 1500×400
     = 384,000 + 864,000 + 189,000 + 600,000 = 2,037,000

Xᵀy = [1410, 2,037,000]
```

**Step 3 — invert the 2×2 matrix by hand.** For `M = [[a,b],[b,d]]`, `M⁻¹ = (1/det)[[d,-b],[-b,a]]`
where `det = ad - b²`:
```
det = 4 × 7,740,000 - 5400² = 30,960,000 - 29,160,000 = 1,800,000

(XᵀX)⁻¹ = (1/1,800,000) × [ 7,740,000   -5,400  ]
                          [ -5,400        4      ]
```

**Step 4 — multiply out `b = (XᵀX)⁻¹Xᵀy`:**
```
b0 = (7,740,000×1410 + (-5400)×2,037,000) / 1,800,000
   = (10,913,400,000 - 10,999,800,000) / 1,800,000
   = -86,400,000 / 1,800,000
   = -48.0                                              ✓ matches Lesson 01 exactly

b1 = (-5400×1410 + 4×2,037,000) / 1,800,000
   = (-7,614,000 + 8,148,000) / 1,800,000
   = 534,000 / 1,800,000
   = 0.29667                                             ✓ matches Lesson 01 exactly
```

The scalar derivation and the matrix derivation are the same operation — the matrix version just
generalizes to any number of features without re-deriving anything.

### The Edge Case That Wrecks This in Practice: Near-Singular (Not Exactly Singular) Matrices

Lesson 01 showed that *exactly* collinear features make `det(XᵀX) = 0`, so inversion fails
outright. The far more dangerous case in real pipelines is when features are *almost* collinear —
inversion doesn't fail, it just becomes numerically catastrophic. Take two features:
```
x1 = [1, 2, 3]
x2 = [1.001, 2.002, 3.004]     # nearly (but not exactly) 1.001 × x1
```

Compute the 2×2 matrix `M = XᵀX` (no intercept, to keep this hand-tractable):
```
x1·x1 = 1+4+9 = 14
x1·x2 = 1×1.001 + 2×2.002 + 3×3.004 = 1.001+4.004+9.012 = 14.017
x2·x2 = 1.001² + 2.002² + 3.004² = 1.002001+4.008004+9.024016 = 14.034021

M = [14        14.017   ]
    [14.017    14.034021]
```

```
det(M) = 14×14.034021 - 14.017² = 196.476294 - 196.476289 = 0.000005
```

The determinant is **not zero, but it's five-millionths** — the matrix is invertible in the
mathematical sense but is *ill-conditioned*. Using `trace = λ₁+λ₂ = 28.034021` and
`det = λ₁λ₂ = 0.000005`, the eigenvalues are approximately `λ₁ ≈ 28.034` and
`λ₂ ≈ det/λ₁ ≈ 0.000005/28.034 ≈ 1.78×10⁻⁷`. The **condition number**
`κ = λ_max/λ_min ≈ 28.034 / 0.000000178 ≈ 1.6×10⁸`.

**Why this number matters mechanically:** a matrix inversion amplifies relative input error by
roughly a factor of `κ`. Float64 gives you about 15–16 significant decimal digits of precision;
with `κ ≈ 1.6×10⁸` (about 8 orders of magnitude), you lose roughly 8 of those digits to
amplification, leaving only 7–8 reliable digits in the result — right at the edge of usability.
Switch to float32 (about 7 significant digits) and the *entire* result becomes numerical noise:
re-running the identical computation with a slightly different summation order (which happens
routinely across CPU/GPU backends) can flip the sign of a coefficient. This is exactly the
mechanism behind "my model's coefficients are wildly different every time I retrain on the same
data" bug reports.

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

## Failure Modes & Production War Stories

- **A "per-feature normalize" step silently normalized per-sample instead**, because a `(5,)`
  mean vector broadcast against a `(3,5)` matrix in the wrong orientation without ever raising an
  error — NumPy broadcasting rules matched shapes that weren't actually semantically compatible.
  Model accuracy dropped from 89% to 54% after a refactor that transposed the feature matrix
  upstream. Diagnosed by printing `X.mean(axis=0)` vs `X.mean(axis=1)` and comparing to the
  expected per-column statistics — they were swapped. Fix: added an explicit shape assertion
  (`assert X.shape[1] == len(feature_names)`) immediately after every data-loading step.

- **Retraining the same model on the same data produced different coefficients on different
  machines.** Root cause: two near-collinear features gave `XᵀX` a condition number of `1.6×10⁸`
  (the exact scenario derived above); float32 on a GPU vs float64 on a CPU accumulated the matrix
  product in a different order, and with 8+ digits of precision already lost to ill-conditioning,
  the remaining digits were noise — coefficients differed by up to 30% between runs. Diagnosed by
  computing `np.linalg.cond(X.T @ X)` and finding it above `1e8`, the conventional danger
  threshold. Fix: switched from explicit `np.linalg.inv` to `np.linalg.lstsq` (which uses a more
  numerically stable SVD-based solve) and added L2 regularization (`λ=1.0`), dropping the
  effective condition number to under `1e4`.

- **A vector-search feature computing full pairwise cosine similarity crashed with an
  out-of-memory error at 1,000,000 embeddings of dimension 768.** The naive code did
  `E @ E.T` to get an `n×n` similarity matrix: `1,000,000 × 1,000,000 × 8 bytes = 8×10¹² bytes = 8
  terabytes` — far beyond any single machine's RAM. It had worked fine in testing at `n=1,000`
  (`1000×1000×8 bytes = 8 MB`), so the bug wasn't caught until the first production-scale run.
  Diagnosed immediately from the `MemoryError` traceback plus a back-of-envelope size calculation.
  Fix: replaced full pairwise similarity with an approximate nearest-neighbor index (e.g. FAISS/
  HNSW), which finds the top-k matches without ever materializing the full `n×n` matrix.

- **A unit test passed with `X @ w` silently doing the wrong computation** because the test used a
  10×10 toy matrix where `n == d`, so `X @ w` and `w @ X` both happened to produce a shape that
  "looked right" even though the actual numbers were computing something different (rows dotted
  with the wrong axis). It shipped, and on real data (`n=50,000`, `d=12`) it crashed immediately
  with a shape-mismatch error — which was lucky; a silent wrong-answer bug on shape-compatible real
  data would have been far worse. Fix: banned same-sized toy dimensions in unit tests going
  forward; test fixtures must use `n ≠ d` specifically so shape bugs cannot hide.

- **A batch-prediction pipeline that worked at 1,000 rows took 40 minutes at 50 million rows**,
  because someone had replaced `X @ w` with a Python list comprehension "for readability" during a
  refactor. NumPy's `@` dispatches to BLAS, which is roughly 100–1000× faster than a Python loop
  (measured directly in Task 4 of this lesson) — at 50 million rows that gap turns a sub-second
  operation into a 40-minute one. Diagnosed via a profiler showing 99.8% of wall-clock time inside
  the list comprehension. Fix: reverted to vectorized `X @ w`; runtime dropped to 0.3 seconds.

---

## Interview-Level Drills

### D1. Derive the normal equation `b = (XᵀX)⁻¹Xᵀy` from the squared-error loss using matrix calculus. State every identity you use.

**Answer:** Start from `L(b) = (y-Xb)ᵀ(y-Xb) = yᵀy - 2bᵀXᵀy + bᵀXᵀXb` (using `yᵀXb = bᵀXᵀy` since
both are scalars). Two identities: `∇_b(cᵀb) = c` (proved by differentiating `Σcᵢbᵢ` term by term)
and `∇_b(bᵀAb) = 2Ab` for symmetric `A` (proved by differentiating `ΣᵢΣⱼbᵢAᵢⱼbⱼ` term by term,
using symmetry to combine the two resulting sums). Applying these with `c=2Xᵀy`, `A=XᵀX` gives
`∇_bL = -2Xᵀy + 2XᵀXb`. Setting this to zero (valid since `XᵀX` is positive semi-definite, so `L`
is convex) yields `XᵀXb = Xᵀy`, hence `b=(XᵀX)⁻¹Xᵀy`.

### D2. Two features have correlation 0.9999 with each other. Why does matrix inversion become unreliable even though `XᵀX` is technically invertible?

**Answer:** Near-perfect correlation makes `XᵀX` ill-conditioned: one eigenvalue stays large while
the other shrinks toward zero (in the worked example, `λ₁≈28.03` vs `λ₂≈1.8×10⁻⁷`, giving condition
number `κ≈1.6×10⁸`). Matrix inversion amplifies relative input/rounding error by roughly a factor
of `κ`. With ~15-16 significant digits of float64 precision and `κ~10⁸`, you lose ~8 digits to
amplification, leaving the result dominated by floating-point noise rather than signal — even
though, in exact arithmetic, the inverse exists and is well-defined.

### D3. `np.linalg.inv(X.T @ X)` raises `LinAlgError: Singular matrix` in a regression pipeline. What's the first thing you check, in order?

**Answer:** First, compute `np.linalg.cond(X.T @ X)` and check the rank via `np.linalg.matrix_rank`
— if rank `<` number of columns, some feature is an exact linear combination of others (check for
duplicated or derived columns, like a "total" column that equals the sum of its parts, exactly the
`rooms = bedrooms + 2` case from Lesson 01). Second, check for a constant column with zero variance
(also causes exact singularity when combined with the intercept term). Third, if rank is full but
`cond` is merely very large (not infinite), it's the near-singular case above — switch to
`np.linalg.lstsq` or add ridge regularization rather than trying to fix the data.

### D4. You need pairwise similarity between 5 million embeddings, each 768-dimensional. Why does `E @ E.T` fail, and what's the standard fix?

**Answer:** `E @ E.T` produces an `n×n` matrix; at `n=5,000,000` that's `5×10⁶ × 5×10⁶ × 8 bytes =
2×10¹⁴ bytes = 200 terabytes` — impossible to materialize on any single machine. The mechanism is
purely `O(n²)` memory, independent of embedding dimension. The standard fix is to never build the
full matrix: use an approximate nearest-neighbor index (FAISS, HNSW, ScaNN) that finds the top-k
most similar items per query in roughly `O(n log n)` time and memory, or process similarity in
small batches/chunks when the full top-k isn't needed, e.g. cosine similarity within tiles of
10,000 × 10,000 (only `800 MB` per tile) streamed one at a time.

### D5. Prove that cosine similarity reduces to a plain dot product once vectors are L2-normalized.

**Answer:** Cosine similarity is defined as `cos(θ) = (a·b)/(|a||b|)`. If `â = a/|a|` and
`b̂ = b/|b|` (unit vectors, so `|â|=|b̂|=1`), then `â·b̂ = (a/|a|)·(b/|b|) = (a·b)/(|a||b|)`, which is
exactly the cosine similarity formula. So `cosine_similarity(a,b) = â·b̂` when both are normalized —
this is why vector databases normalize embeddings once at index-build time and then use plain,
cheaper dot products (or even integer/quantized dot products) at query time instead of recomputing
norms on every comparison.

### D6. At roughly what scale does the `O(d³)` cost of `(XᵀX)⁻¹` in closed-form linear regression start to dominate, and what do you switch to?

**Answer:** Computing `XᵀX` costs `O(nd²)` and inverting it costs `O(d³)`. For `n` in the
thousands to low millions and `d` under a few hundred, this is fast (milliseconds to low seconds).
The `d³` term starts to dominate once `d` reaches the low thousands — e.g. `d=2000` means
`d³=8×10⁹` floating-point operations for the inversion alone, which is seconds-to-minutes even on
optimized BLAS, and `d=10,000` (`d³=10¹²`) becomes impractical to invert directly. At that point
you switch to iterative solvers that never form the inverse explicitly — gradient descent / SGD
(Lesson 03), conjugate gradient, or QR-based least squares — all of which scale roughly linearly
in `d` per iteration instead of cubically.

---

## Summary

- Scalar → Vector → Matrix → Tensor: increasing dimensions
- Vectors aren't abstract — they're features, weights, embeddings, gradients, and activations, all in the same numerical form
- Dot product = multiply element-wise, sum = the core operation of linear models
- Matrix multiply = batch dot products = how neural networks compute
- A neural network forward pass is just alternating matrix multiplies and non-linearities — no hidden magic
- Shape tracking is the most important debugging skill
- Broadcasting removes the need for explicit loops
- The normal equation `b=(XᵀX)⁻¹Xᵀy` follows directly from setting the matrix-calculus gradient of squared error to zero
- Condition number `κ = λ_max/λ_min` predicts how much rounding error matrix inversion amplifies — `κ > 10⁸` in float64 is a red flag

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
# This gives you the exact best-fit weights (derived from first principles below)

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

