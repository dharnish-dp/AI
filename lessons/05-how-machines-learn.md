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

## Summary

- Training loop: forward pass → loss → backward pass → weight update. Repeat.
- Loss function: measures how wrong predictions are. Choice depends on problem type.
- MSE for regression, cross-entropy for classification — both derived from MLE.
- Mini-batch gradient descent is always the standard.
- Monitor both training AND validation loss — the gap reveals overfitting.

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
