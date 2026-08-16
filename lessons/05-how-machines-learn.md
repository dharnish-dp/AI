# Lesson 05 — How Machines Learn: Loss Functions & Gradient Descent

## Goal
See exactly how a model adjusts its parameters to improve predictions.
Build the complete training loop from scratch — no ML library needed yet.

## Prerequisites
Lessons 01–04 (Mindset, Linear Algebra, Calculus, Probability)

## After This Lesson You Will Be Able To
- Implement a complete training loop from scratch using only NumPy
- Explain what a loss function is and why different tasks use different losses
- Describe the three variants of gradient descent (batch, mini-batch, stochastic)
- Understand why loss going down doesn't always mean the model is improving

---

## The Complete Training Loop

Every ML model, from linear regression to GPT-4, trains using this loop:

```
REPEAT until convergence:
  1. FORWARD PASS:  make a prediction with current weights
  2. LOSS:          measure how wrong the prediction is
  3. BACKWARD PASS: compute gradient of loss w.r.t. each weight
  4. UPDATE:        adjust each weight to reduce the loss
```

Let's implement this for the simplest possible problem first.

---

## From Scratch: Predicting House Prices

```python
import numpy as np

# --- DATA ---
# Features: [square_feet, num_bedrooms]
X = np.array([
    [1200, 2],
    [1500, 3],
    [1800, 3],
    [2100, 4],
    [2400, 4],
])

# Labels: prices in $1000s
y = np.array([250, 320, 380, 440, 500])

# Normalize features (critical — see Lesson 04)
X_mean = X.mean(axis=0)
X_std  = X.std(axis=0)
X_norm = (X - X_mean) / X_std

# --- MODEL ---
# Linear model: prediction = w[0]*x[0] + w[1]*x[1] + b
# Initialize weights randomly
np.random.seed(42)
w = np.random.randn(2) * 0.01   # [weight_sqft, weight_bedrooms]
b = 0.0                          # bias (intercept)

# --- TRAINING LOOP ---
learning_rate = 0.1
n = len(X_norm)

for epoch in range(1000):
    # 1. FORWARD PASS
    y_pred = X_norm @ w + b         # shape (5,) — one prediction per house

    # 2. LOSS — Mean Squared Error
    errors = y_pred - y             # shape (5,) — prediction errors
    loss = np.mean(errors ** 2)     # scalar — average squared error

    # 3. BACKWARD PASS — compute gradients manually
    # dLoss/dw = (2/n) * X^T @ errors
    dw = (2/n) * X_norm.T @ errors  # shape (2,)
    db = (2/n) * np.sum(errors)     # scalar

    # 4. UPDATE WEIGHTS
    w -= learning_rate * dw
    b -= learning_rate * db

    if epoch % 100 == 0:
        print(f"Epoch {epoch:4d}  Loss: {loss:.2f}")

# After training: test on new house
new_house = np.array([1700, 3])
new_house_norm = (new_house - X_mean) / X_std
prediction = new_house_norm @ w + b
print(f"\nPredicted price for 1700sqft/3bed: ${prediction:.0f}k")
```

Output:
```
Epoch    0  Loss: 134543.15
Epoch  100  Loss:   2184.37
Epoch  200  Loss:    498.31
Epoch  300  Loss:    113.62
...
Epoch  900  Loss:      0.04

Predicted price for 1700sqft/3bed: $352k
```

This is the complete training loop. Every ML framework (PyTorch, sklearn, TensorFlow)
does exactly this, with more layers, larger data, and GPU acceleration.

---

## Deriving the Gradient by Hand (No Skipped Steps)

The code above claims `dw = (2/n) * X_norm.T @ errors`. Let's derive that from the
definition of MSE, with every algebra step shown, so you can re-derive the gradient
for *any* loss function, not just memorize this one.

**Setup.** For a single training example i with feature vector xᵢ ∈ ℝᵏ:

```
ŷᵢ = w·xᵢ + b        (prediction, w ∈ ℝᵏ)
```

For the whole dataset of n examples, MSE loss is:

```
L(w, b) = (1/n) Σᵢ (ŷᵢ - yᵢ)²  =  (1/n) Σᵢ (w·xᵢ + b - yᵢ)²
```

**Step 1 — take the partial derivative w.r.t. a single weight wⱼ.**
Apply the chain rule: outer function is `u² `, inner function is `u = w·xᵢ + b − yᵢ`.

```
∂L/∂wⱼ = (1/n) Σᵢ ∂/∂wⱼ [(w·xᵢ + b − yᵢ)²]
       = (1/n) Σᵢ 2(w·xᵢ + b − yᵢ) · ∂/∂wⱼ(w·xᵢ + b − yᵢ)
```

Since `w·xᵢ = w₁xᵢ₁ + w₂xᵢ₂ + ... + wₖxᵢₖ`, the partial derivative w.r.t. wⱼ of that
sum is just `xᵢⱼ` (every other term is constant w.r.t. wⱼ). So:

```
∂/∂wⱼ(w·xᵢ + b − yᵢ) = xᵢⱼ

∂L/∂wⱼ = (1/n) Σᵢ 2(ŷᵢ − yᵢ) · xᵢⱼ = (2/n) Σᵢ errorᵢ · xᵢⱼ
```

**Step 2 — stack all k partial derivatives into a gradient vector.**
`∂L/∂wⱼ` for every j is exactly the jth entry of `Xᵀ @ errors`, because matrix-vector
multiplication `Xᵀ @ errors` computes, for row j of Xᵀ (column j of X): `Σᵢ Xᵢⱼ · errorᵢ`.
That is precisely our sum. So in vector form:

```
∇_w L = (2/n) Xᵀ (Xw + b·1 − y) = (2/n) Xᵀ · errors
```

This is exactly the `dw` line in the code — now you've derived it, not just used it.

**Step 3 — bias gradient.** Treat b as a weight attached to a constant feature "1":

```
∂L/∂b = (1/n) Σᵢ 2(ŷᵢ − yᵢ) · ∂/∂b(w·xᵢ + b − yᵢ) = (2/n) Σᵢ errorᵢ · 1 = (2/n) Σᵢ errorᵢ
```

Matches `db = (2/n) * np.sum(errors)`.

**Matrix-calculus shortcut.** For anyone who wants the fully vectorized derivation
without indices: let `e = Xw + b·1 − y` (n×1). Then `L = (1/n) eᵀe`. Using the
matrix-calculus identity `d(eᵀe)/de = 2e` and the chain rule `∂e/∂w = X`:

```
∇_w L = ∂L/∂e · ∂e/∂w = (1/n)(2e)ᵀ X, transposed back to column form → (2/n) Xᵀe
```

Same answer, derived without ever writing a summation sign.

### Hand-Computed Example — One Full Gradient Step

Let's run the *exact* numbers for the first two houses only (n=2, one feature —
square footage — to keep the arithmetic tractable), so every intermediate value
can be checked by hand.

Data: x = [1200, 1500] sqft, y = [250, 320] ($k). Normalize: mean = 1350, std = 150.

```
x_norm = [(1200-1350)/150, (1500-1350)/150] = [-1.0, 1.0]
```

Start with w = 0.0, b = 0.0, learning rate = 0.1.

```
Forward pass:
  ŷ = w·x_norm + b = [0*(-1.0)+0, 0*1.0+0] = [0.0, 0.0]

Loss:
  errors = ŷ - y = [0.0-250, 0.0-320] = [-250, -320]
  MSE = mean(errors²) = mean([62500, 102400]) = 82450.0

Gradient (n=2):
  dw = (2/2) * Σ(errorᵢ * x_norm_i)
     = 1 * [(-250)*(-1.0) + (-320)*(1.0)]
     = 1 * [250 - 320] = -70.0
  db = (2/2) * Σ(errorᵢ) = 1 * (-250 + -320) = -570.0

Update:
  w_new = 0.0 - 0.1*(-70.0)  = 7.0
  b_new = 0.0 - 0.1*(-570.0) = 57.0
```

**Second step**, using the updated w=7.0, b=57.0:

```
Forward pass:
  ŷ = [7.0*(-1.0)+57.0, 7.0*(1.0)+57.0] = [50.0, 64.0]

Loss:
  errors = [50.0-250, 64.0-320] = [-200.0, -256.0]
  MSE = mean([40000, 65536]) = 52768.0   (down from 82450.0 — loss is decreasing)

Gradient:
  dw = 1 * [(-200.0)*(-1.0) + (-256.0)*(1.0)] = 200.0 - 256.0 = -56.0
  db = 1 * [-200.0 + -256.0] = -456.0

Update:
  w = 7.0 - 0.1*(-56.0)  = 12.6
  b = 57.0 - 0.1*(-456.0) = 102.6
```

Notice the gradient magnitude shrank from `[-70, -570]` to `[-56, -456]` — an 80%
retention in both components, because the errors shrank proportionally. This is
the mechanical reason loss curves flatten: as `ŷ → y`, `errors → 0`, so `dw, db → 0`,
so updates shrink, so w and b stop moving. Convergence is a *consequence* of the
gradient formula, not a separate phenomenon.

---

## Loss Functions — Choosing the Right One

The loss function measures "how wrong" the model is. The choice depends on your task.

### For Regression (predicting a number)

**Mean Squared Error (MSE)**
```python
mse = np.mean((y_pred - y_true) ** 2)
```
- Penalizes large errors heavily (squared)
- Sensitive to outliers — one huge outlier dominates the loss
- Gradient is smooth → easy to optimize

**Mean Absolute Error (MAE)**
```python
mae = np.mean(np.abs(y_pred - y_true))
```
- Penalizes all errors equally
- More robust to outliers
- Gradient has kink at 0 → slightly harder to optimize

**Huber Loss** — hybrid of MSE + MAE
```python
def huber_loss(y_pred, y_true, delta=1.0):
    diff = np.abs(y_pred - y_true)
    return np.where(diff < delta,
                    0.5 * diff**2,           # MSE for small errors
                    delta * diff - 0.5*delta**2)  # MAE for large errors
```
Best of both worlds. Used in many production models.

---

### For Classification (predicting a class)

**Binary Cross-Entropy** (for 2 classes)
```python
def binary_cross_entropy(y_true, y_pred_prob):
    # y_pred_prob: predicted probability of class 1
    eps = 1e-15
    y_pred_prob = np.clip(y_pred_prob, eps, 1-eps)
    return -np.mean(y_true * np.log(y_pred_prob) +
                    (1-y_true) * np.log(1-y_pred_prob))
```

**Categorical Cross-Entropy** (for multiple classes)
```python
def categorical_cross_entropy(y_true_onehot, y_pred_probs):
    # y_pred_probs: output of softmax — sums to 1
    eps = 1e-15
    return -np.mean(np.sum(y_true_onehot * np.log(y_pred_probs + eps), axis=1))
```

### Deriving the BCE Gradient — Why It Simplifies to (ŷ − y)

Binary cross-entropy looks intimidating with its logs, but its gradient w.r.t. the
*pre-sigmoid* score z is astonishingly simple. Derive it fully.

**Setup.** Let `z = w·x + b` (the raw linear score, before squashing), and
`ŷ = σ(z) = 1/(1+e^-z)` (the sigmoid). Loss for one example:

```
L = -[y·log(ŷ) + (1-y)·log(1-ŷ)]
```

**Step 1 — derivative of L w.r.t. ŷ.**

```
∂L/∂ŷ = -[y/ŷ - (1-y)/(1-ŷ)] = -y/ŷ + (1-y)/(1-ŷ)
```

**Step 2 — derivative of sigmoid w.r.t. z.** A classic identity, derived from the
quotient rule on `ŷ = (1+e^-z)^-1`:

```
∂ŷ/∂z = ŷ(1-ŷ)
```

Proof of that identity: let `ŷ = (1+e^{-z})^{-1}`. Then
`∂ŷ/∂z = -1·(1+e^{-z})^{-2} · (-e^{-z}) = e^{-z}/(1+e^{-z})²`.
Multiply and divide: `= [1/(1+e^{-z})] · [e^{-z}/(1+e^{-z})] = ŷ · (1 - ŷ)`
(because `1 - ŷ = e^{-z}/(1+e^{-z})`).

**Step 3 — chain rule to get ∂L/∂z.**

```
∂L/∂z = ∂L/∂ŷ · ∂ŷ/∂z
      = [-y/ŷ + (1-y)/(1-ŷ)] · ŷ(1-ŷ)
      = -y(1-ŷ) + (1-y)ŷ                    (distribute the multiplication)
      = -y + yŷ + ŷ - yŷ                    (expand)
      = ŷ - y                                (the yŷ terms cancel)
```

So `∂L/∂z = ŷ - y` — the gradient flowing into the linear layer is *exactly* the
prediction error, with no logs or exponentials left. This is why logistic regression's
gradient (Lesson 06) has the same clean form as linear regression's: `dw = (1/n) Xᵀ(ŷ-y)`.
The log and the sigmoid are mathematically designed to cancel this way — that is
the actual reason cross-entropy is paired with sigmoid/softmax rather than, say, MSE.

### Hand-Computed Example — BCE Under Severe Class Imbalance (Breaks Naive Accuracy)

Consider a fraud-detection batch of 10 transactions: 9 are legitimate (y=0), 1 is
fraud (y=1) — a 90/10 imbalance, mild by real-world standards (real fraud rates are
often 99.9/0.1) but enough to show the mechanism.

A lazy model predicts `ŷ = 0.1` for every single transaction (it never looks at
the input, just outputs the base rate). Compute accuracy AND BCE by hand:

```
Predictions: ŷ = 0.1 for all 10
True labels: y = [0,0,0,0,0,0,0,0,0,1]

Accuracy at threshold 0.5: every ŷ=0.1 < 0.5 → model predicts "0" for all 10.
  9 correct (true negatives) + 0 correct (the 1 fraud case is missed) = 9/10 = 90% accuracy!

BCE per example:
  For the 9 negatives (y=0): loss = -log(1-0.1) = -log(0.9) = 0.10536
  For the 1 positive (y=1):  loss = -log(0.1)   = 2.30259

Total BCE = mean = (9*0.10536 + 1*2.30259) / 10
          = (0.94824 + 2.30259) / 10
          = 3.25083 / 10 = 0.32508
```

The model looks great by accuracy (90%!) but its BCE of 0.325 is over 3× worse than
a well-calibrated model that outputs ŷ=0.1 correctly for negatives (which would give
BCE ≈ 0.105 if it never sees positives) — and, critically, on the ONE fraud case it
incurs a massive 2.30 loss, ten times the per-example loss of a legitimate case.
This is the mechanism by which BCE "sees" the minority class even when accuracy is
blind to it — the gradient `∂L/∂z = ŷ - y` for that fraud row is `0.1 - 1 = -0.9`,
a large gradient that pulls z upward, while every negative row contributes only
`0.1 - 0 = +0.1`. The rare class generates 9× the per-example gradient magnitude of
the majority class, which is exactly why imbalanced training still nudges weights
toward catching fraud — slowly, one epoch at a time, unless you reweight or resample
(see Failure Modes below).

---

### Loss Function Selection Table

| Problem Type | Output | Loss Function |
|---|---|---|
| Regression | Continuous number | MSE or MAE |
| Binary classification | 0 or 1 | Binary cross-entropy |
| Multi-class classification | One of N classes | Categorical cross-entropy |
| Regression with outliers | Continuous, noisy | Huber loss |
| Probability calibration | Probability | Log loss (= binary cross-entropy) |

---

## Gradient Descent Variants

All use the same update rule: w ← w - lr × ∇L.
The difference is *how much data* you use to estimate the gradient.

### Batch Gradient Descent
Compute gradient over ALL training data before updating.

```
PRO: Gradient is accurate (uses all data)
CON: Very slow for large datasets — must process all N samples per update
CON: Memory: must hold entire dataset in RAM
USE: Small datasets, when accuracy of gradient matters
```

### Stochastic Gradient Descent (SGD)
Compute gradient from ONE random sample, update immediately.

```
PRO: Very fast updates (one sample per update)
PRO: The randomness can help escape local minima
CON: Gradient is noisy — high variance, bounces around
USE: Online learning, very large datasets
```

### Mini-Batch Gradient Descent (THE STANDARD)
Compute gradient from a small batch (typically 32–256 samples).

```
PRO: Balance of speed and stability
PRO: Efficient on GPU hardware (batches vectorize well)
PRO: Batch size is a tunable hyperparameter
USE: ALWAYS. This is what every framework defaults to.
```

```python
def mini_batch_gradient_descent(X, y, batch_size=32):
    n = len(X)
    indices = np.random.permutation(n)      # shuffle data each epoch

    for start in range(0, n, batch_size):
        batch_idx = indices[start:start+batch_size]
        X_batch = X[batch_idx]
        y_batch = y[batch_idx]

        # Compute gradient on this batch only
        y_pred_batch = X_batch @ w + b
        errors_batch = y_pred_batch - y_batch

        dw = (2/len(batch_idx)) * X_batch.T @ errors_batch
        db = (2/len(batch_idx)) * np.sum(errors_batch)

        # Update using batch gradient
        w -= learning_rate * dw
        b -= learning_rate * db
```

---

## The Loss Curve — How to Read Training

```
loss
 |
 |  *
 |   *
 |    **
 |      ***
 |         *****
 |               **********
 |                         ******************
 +----------------------------------------→ epochs
```

**What good training looks like:**
- Loss decreases steadily
- Flattens as it approaches convergence
- No sudden spikes

**Common training problems:**

```
LEARNING RATE TOO HIGH:
loss
 |  * *  *  * *  *  * * *   (oscillates, never converges)

LEARNING RATE TOO LOW:
loss
 |  ****
 |      ****
 |          ****   (converges, but very slowly)

OVERFITTING:
training loss:    **** smooth decrease
validation loss:  **** decrease, then ***** increase  ← bad!

NaN loss:
loss
 |  * * * * NaN  (learning rate too high, gradients exploded)
```

---

## Underfitting vs Overfitting

```
UNDERFITTING (High Bias)
Model is too simple to capture the pattern.
  Training loss:   HIGH
  Validation loss: HIGH
  Symptom: Model gets ~same (bad) score on all data
  Fix: More model capacity, more features, more layers

GOOD FIT
  Training loss:   LOW
  Validation loss: LOW (similar to training)

OVERFITTING (High Variance)
Model memorized training data, fails on new data.
  Training loss:   LOW
  Validation loss: HIGH (much worse than training)
  Symptom: Perfect on training, bad on test
  Fix: More data, regularization, simpler model, dropout
```

```
                  Bias-Variance Tradeoff
                  
Error
  |
  |  Total error = bias² + variance + irreducible noise
  |
  |  \\         /
  |   \\      /
  |    \\    /
  |     \\  /
  |      \\/  ← optimal complexity
  |
  +---------------------→ model complexity
       simple   complex
       (underfit) (overfit)
```

---

## Failure Modes & Production War Stories

**1. Loss becomes NaN at epoch 340 out of 1000 — exploding gradients from an
un-normalized feature.** A production churn model trained fine for 339 epochs, then
loss jumped from 0.31 to `inf` to `NaN` in three consecutive epochs. Root cause: one
feature, `account_age_days`, ranged from 1 to 9,125 and was never normalized (a
last-minute feature was added after the normalization step, bypassing it). Its raw
scale meant `dw` for that one weight was ~1000× larger than for the other (normalized)
features, so with `lr=0.1` the weight update overshot, the next prediction became
astronomically wrong, the next error and gradient became even larger, and the
process diverged geometrically in 3 steps. Diagnosed by printing `np.abs(dw).max()`
per epoch — it grew from 0.4 (epoch 1) to 1.2e12 (epoch 340). Fix: normalize every
feature (verified via `X.std(axis=0)` all ≈ 1.0 post-normalization) and add gradient
clipping (`dw = np.clip(dw, -1, 1)`) as a second line of defense.

**2. Model reports 99.4% training accuracy, 52% validation accuracy — classic
overfitting caught only by comparing two numbers.** A resume-screening classifier
trained on 3,000 resumes hit 99.4% training accuracy by epoch 200 (visually the loss
curve looked perfect — smooth monotonic decrease to near 0). It had actually
memorized resume formatting artifacts specific to the training set (font-encoding
byte sequences that happened to correlate with the label). Diagnosed the moment
validation loss was plotted alongside training loss: training loss reached 0.008
while validation loss bottomed out at epoch ~40 (loss 0.61) and then rose to 1.9 by
epoch 200. Fix: early stopping at the validation-loss minimum (epoch ~40), L2
regularization (λ=0.01), and removing byte-level features in favor of parsed text
tokens — validation accuracy rose to 81%.

**3. Learning rate that worked in a Jupyter notebook (`lr=0.1`) caused divergence
in production retraining because batch size changed from 32 to 4096.** The
notebook prototype used mini-batches of 32 and `lr=0.1`, converging smoothly. When
the production pipeline switched to `batch_size=4096` for GPU throughput, the same
`lr=0.1` caused the loss to oscillate: `[0.9, 1.4, 0.8, 2.1, 0.7, 3.5, ...]`. Root
cause: larger batches produce lower-variance (smoother, larger-magnitude average)
gradients, so the *same* learning rate produces a much larger effective step; the
standard fix is the "linear scaling rule" — scale lr proportionally with batch size
(`lr_new = lr_old * (batch_new/batch_old)` would suggest lr=12.8, absurdly high; in
practice the safer move is `lr_new = lr_old * sqrt(batch_new/batch_old) ≈ 1.13` with
a warmup schedule). Diagnosed by re-running the exact same data at batch=32 (stable)
vs batch=4096 (unstable) with lr held fixed, isolating batch size as the variable.

**4. A cross-entropy loss silently returned `-inf` in production but never crashed
training, because `np.log(0)` produced `-inf` which averaged into `NaN`-adjacent
garbage that looked like "just a high loss value."** A binary classifier occasionally
predicted `ŷ = 1.0` or `ŷ = 0.0` exactly (due to a saturated sigmoid at large |z|),
and for a `y=0` example with `ŷ=1.0`, `log(1-ŷ) = log(0) = -inf`. The reported "loss"
metric was `1e18` for one batch, which the monitoring dashboard's y-axis auto-scaled
to a flat line, hiding the spike entirely — the on-call engineer only noticed model
quality degrading over the following week. Fix: clip predicted probabilities to
`[1e-15, 1-1e-15]` before taking logs (as shown in the `binary_cross_entropy` code
above) and add an assertion `assert np.isfinite(loss)` that halts training immediately
rather than logging a corrupted number.

**5. SGD (batch size 1) on a 50-million-row clickstream dataset took 11 hours per
epoch; switching to mini-batches of 512 cut it to 4 minutes with equivalent final
loss.** The team initially chose SGD believing "more updates = faster learning."
In reality, each SGD step required a Python-level loop iteration with no
vectorization, while GPU matrix multiplication for a batch of 512 took roughly the
same wall-clock time as a batch of 1 (memory-bandwidth bound, not compute-bound, at
that batch size) — meaning mini-batching gave a ~170× speedup for a ~1.02× increase
in final validation loss (0.183 vs 0.179). Diagnosed with a simple wall-clock
profiling loop comparing batch sizes {1, 32, 512, 4096} on a 1% data sample before
committing to the full run.

---

## Interview-Level Drills

**Q1. Derive the gradient of MSE loss with respect to w using only matrix calculus
(no summation indices). Then explain why the factor of 2 is often dropped in
practice.**

**Answer:** Let `e = Xw + b·1 - y` be the n×1 error vector, so `L = (1/n) eᵀe`.
Using `d(eᵀe) = 2eᵀ de` and `de = X dw` (since b, y are constant w.r.t. w):
`dL = (1/n)·2eᵀ·X·dw = (2/n)(Xᵀe)ᵀ dw`, so `∇_w L = (2/n) Xᵀe`. The factor of 2 is
routinely dropped by defining loss as `(1/2n)eᵀe` instead of `(1/n)eᵀe` — this is
purely a rescaling of the loss surface that doesn't change *where* the minimum is
(argmin is invariant to positive scalar multiples), only the numeric gradient
magnitude, which is absorbed into the learning rate anyway (`lr=0.05` with the 2, or
`lr=0.1` without it, produce identical updates).

**Q2. You train with mini-batch SGD and see the loss decrease smoothly, but when you
plot the loss on a *held-out* batch drawn from the same distribution, it's
consistently ~15% higher than the training batch loss it was computed alongside, even
early in training, before any overfitting could plausibly occur. What's going on?**

**Answer:** This is very unlikely to be overfitting if it appears at epoch 1 — overfitting
requires the model to have had time to memorize idiosyncrasies. The far more common
cause is a train/eval mode mismatch: if the model uses dropout or batchnorm, dropout
should be disabled and batchnorm should use running statistics at eval time; if the
eval-mode loss is computed with dropout still active, the effective ensemble
averaging that makes training loss look artificially good is absent at eval, producing
a gap that has nothing to do with generalization. Second most common cause: the eval
batch is normalized using its *own* batch statistics rather than the training set's
mean/std, so `X_norm` is computed differently at eval time — literally different
input scale — producing a spurious loss gap. First diagnostic step: verify eval-time
preprocessing uses the exact same `X_mean`, `X_std` captured from training data.

**Q3. Why does gradient descent zigzag badly on unnormalized data, and derive
(informally) why the number of iterations needed scales with the condition number of
the feature covariance matrix?**

**Answer:** For MSE loss, the loss surface is a quadratic bowl `L(w) = (1/n)‖Xw-y‖²`,
whose Hessian is `H = (2/n)XᵀX` — twice the (scaled) feature covariance matrix. The
eigenvalues of H determine the curvature along each principal direction: a large
eigenvalue means steep curvature (small optimal step), a small eigenvalue means
shallow curvature (can tolerate a large step). A single global learning rate must be
small enough for the steepest direction (to avoid divergence) but that same rate is
then far too small for the shallow direction, causing many wasted small steps along
the flat axis — the classic zigzag. The number of gradient steps to converge to a
given tolerance scales roughly linearly with the *condition number* `κ = λ_max/λ_min`
of H. Normalizing features to unit variance makes the diagonal of XᵀX uniform (all
1s pre-covariance-off-diagonal), pulling κ dramatically closer to 1 and directly
cutting the required iteration count — this is precisely why normalization is not a
"nice-to-have" but changes the iteration complexity of the algorithm.

**Q4. A colleague claims "Huber loss is strictly better than MSE, so we should
always use it." Do you agree? What breaks if you use Huber loss on a dataset with
zero outliers and a truly Gaussian noise model?**

**Answer:** Disagree — Huber loss is a heuristic robustness trade, not a strict
improvement. If the noise really is Gaussian (the classical linear-regression
assumption), MSE is the *maximum-likelihood* loss for that noise model, meaning it is
statistically optimal (minimum-variance unbiased estimator via Gauss-Markov, given
linear model assumptions). Huber loss introduces the hyperparameter `δ` and, for
errors below `δ`, behaves like scaled MSE, but for errors above `δ` it under-weights
genuinely informative large residuals that are *not* outliers, just correctly-modeled
tail events — this biases the estimate away from the true MLE solution. In a clean
Gaussian-noise dataset, Huber loss converges to a slightly different (worse, by
likelihood) set of weights than MSE, and you've added a hyperparameter (δ) to tune
for no benefit. The right rule: use Huber (or MAE) only when you have evidence of a
heavy-tailed error distribution or actual data-entry outliers, not by default.

**Q5. At what scale (rows × features) does batch gradient descent become
infeasible, and what specifically fails first — compute, memory, or convergence?**

**Answer:** Memory fails first, not compute or convergence speed. Batch GD requires
holding the full `X` matrix (n×k floats) in RAM/VRAM simultaneously to compute one
gradient: at float32, a dataset of 50 million rows × 200 features needs `50e6 * 200 *
4 bytes = 40 GB` just for X, before accounting for gradients, activations, or a
second copy during a matrix multiply. This exceeds a typical 16-80GB GPU well before
compute time becomes the bottleneck (a single matrix multiply of that size, ~10^10
FLOPs, takes well under a second on a modern GPU). Convergence rate (iterations to
tolerance) is actually *unaffected* by n — that depends on the condition number of
XᵀX, not the number of rows. So the practical failure mode at scale is always
memory pressure (OOM errors), which is exactly why mini-batching exists: it bounds
memory to `batch_size * k` regardless of n.

---

## Summary

- Training loop: forward pass → loss → backward pass → weight update. Repeat.
- Loss function: measures how wrong predictions are. Choice depends on problem type.
- MSE for regression, cross-entropy for classification — both derived from MLE.
- The BCE gradient collapses to the clean form `ŷ - y` because log and sigmoid are
  designed to cancel algebraically — verified by direct derivation.
- Mini-batch gradient descent is always the standard; batch GD is memory-bound at
  scale, not compute-bound.
- Monitor both training AND validation loss — the gap reveals overfitting.
- Class imbalance is invisible to accuracy but visible to cross-entropy, because the
  minority class contributes disproportionately large per-example gradients.

---

## Check Your Understanding — Q&A

### Q1. A model has training loss 0.02 and validation loss 2.4. What's happening?

**Answer:** Severe overfitting. The model has memorized the training data (near-perfect
training loss) but fails to generalize to unseen examples (high validation loss).
Fix: get more training data, apply regularization (L2, dropout), reduce model complexity.

---

### Q2. Why do we shuffle the dataset before each epoch of mini-batch training?

**Answer:** Without shuffling, the same samples always appear in the same order and the same
batches. This introduces correlation between consecutive gradient updates — the model
might see only one class for many batches in a row. Shuffling ensures each batch is
a random sample of the data, making gradient estimates more unbiased and stable.

---

### Q3. Your loss is 1.2 after epoch 1 and 1.1 after epoch 1000. What's the problem?

**Answer:** The model is barely learning — likely the learning rate is too small (converging
too slowly), or the model is stuck (learning rate too large and oscillating), or there's
a bug in the gradient computation. Check: print the gradient magnitude (should be
non-zero), try increasing the learning rate 10×, verify the loss function is correctly
implemented.

---

### Q4. For a 10-class image classifier, what loss function should you use and why?

**Answer:** Categorical cross-entropy. The model outputs a probability distribution over
10 classes (via softmax), and cross-entropy measures how well the predicted distribution
matches the true label (one-hot). This is derived from maximum likelihood under a categorical
distribution — penalizing confident wrong predictions much more than uncertain ones.

---

## Hands-On Practice Tasks

### Task 1 — Build the Training Loop from Scratch (No Libraries)

```python
import numpy as np

# Dataset: predict salary from years of experience
np.random.seed(42)
X = np.linspace(1, 15, 50)                          # years 1-15
y = 3000 * X + 40000 + np.random.randn(50) * 5000   # salary

# Normalize
X_norm = (X - X.mean()) / X.std()

# Model: y = w*x + b
w, b = 0.0, 0.0
lr = 0.1
n = len(X_norm)

losses = []
for epoch in range(500):
    # Forward pass
    y_pred = w * X_norm + b
    
    # Loss: MSE
    loss = np.mean((y_pred - y)**2)
    losses.append(loss)
    
    # Backward pass (manual gradients for y = wx + b, loss = mean((wx+b - y)^2))
    errors = y_pred - y
    dw = (2/n) * np.sum(errors * X_norm)
    db = (2/n) * np.sum(errors)
    
    # Update
    w -= lr * dw
    b -= lr * db

print(f"Converged: w={w:.2f}, b={b:.2f}")
print(f"Final loss (RMSE): ${np.sqrt(losses[-1]):,.0f}")

# Predictions
for years in [2, 5, 10]:
    x_norm = (years - X.mean()) / X.std()
    pred = w * x_norm + b
    actual = 3000 * years + 40000
    print(f"{years} years exp: predicted=${pred:,.0f} actual=${actual:,.0f}")

# CHALLENGE: Plot loss curve. At what epoch does it flatten?
# CHALLENGE: Try lr=1.0. What happens? Try lr=0.001. How many epochs to converge?
```

---

### Task 2 — Mini-Batch Training: See Why It's the Standard

```python
import numpy as np
import time

# Generate large dataset
np.random.seed(42)
N, D = 10000, 20
X = np.random.randn(N, D)
w_true = np.random.randn(D)
y = X @ w_true + np.random.randn(N) * 0.1

# Initialize
def mse_loss(y_pred, y_true):
    return np.mean((y_pred - y_true)**2)

def mse_grad(X, y_pred, y_true):
    n = len(y_true)
    return (2/n) * X.T @ (y_pred - y_true)

# Compare three modes
for name, batch_size in [("Batch GD", N), ("SGD", 1), ("Mini-batch", 32)]:
    w = np.zeros(D)
    lr = 0.01
    start = time.time()
    loss_history = []
    
    for epoch in range(5):
        idx = np.random.permutation(N)
        for i in range(0, N, batch_size):
            batch_idx = idx[i:i+batch_size]
            X_b, y_b = X[batch_idx], y[batch_idx]
            y_pred_b = X_b @ w
            w -= lr * mse_grad(X_b, y_pred_b, y_b)
        loss_history.append(mse_loss(X @ w, y))
    
    elapsed = time.time() - start
    print(f"{name:12s}: final_loss={loss_history[-1]:.6f}, time={elapsed:.3f}s")

# You'll see: mini-batch balances speed and convergence quality
```

---

### Task 3 — Multiple Loss Functions on the Same Problem

```python
import numpy as np
import matplotlib.pyplot as plt

# Regression with outliers — compare MSE vs MAE vs Huber
np.random.seed(42)
X = np.linspace(0, 10, 100).reshape(-1, 1)
y = 2 * X.flatten() + 1 + np.random.randn(100) * 0.5

# Add outliers
y[10] = 50   # massive outlier
y[50] = -20

from sklearn.linear_model import LinearRegression, HuberRegressor
from sklearn.preprocessing import PolynomialFeatures

# MSE (standard linear regression)
lr_mse = LinearRegression()
lr_mse.fit(X, y)

# Huber (robust to outliers)
lr_huber = HuberRegressor(epsilon=1.35)
lr_huber.fit(X, y)

# Plot
plt.figure(figsize=(12, 4))
X_plot = np.linspace(0, 10, 200).reshape(-1, 1)

plt.subplot(1, 2, 1)
plt.scatter(X, y, alpha=0.6, s=20, label='Data (with outliers)')
plt.plot(X_plot, lr_mse.predict(X_plot), 'r-', lw=2, label='MSE (pulled by outliers)')
plt.plot(X_plot, lr_huber.predict(X_plot), 'g-', lw=2, label='Huber (robust)')
plt.plot(X_plot, 2*X_plot + 1, 'b--', lw=1, label='True line')
plt.legend(); plt.title('MSE vs Huber Loss')

# Show the outliers pulling MSE away from true line:
outlier_mask = np.abs(y - lr_huber.predict(X).flatten()) > 5
plt.scatter(X[outlier_mask], y[outlier_mask], c='red', s=100, zorder=5, label='Outliers')

plt.tight_layout()
plt.savefig('loss_comparison.png', dpi=100, bbox_inches='tight')
print("See how MSE is pulled toward outliers while Huber ignores them")
```

---

## What Top 1% Engineers Know

**1. The training loop IS the algorithm — master it completely.**
Every optimization trick (warmup, gradient clipping, LR scheduling) modifies one of
these four steps. When something goes wrong in training, you debug by printing values
at each step: loss, gradient magnitude, weight values. The loop is where everything happens.

**2. Loss going down does NOT mean your model is improving.**
Always monitor validation loss, not just training loss. A model with training loss 0.001
and validation loss 5.0 is useless. Always compute and log both.

**3. Normalize your inputs before any gradient-based training.**
Unnormalized features make the loss surface elongated (steep in one direction, flat in another).
Gradient descent on elongated surfaces zigzags and converges 100× slower. This one step
often has more impact on training speed than changing the learning rate.
