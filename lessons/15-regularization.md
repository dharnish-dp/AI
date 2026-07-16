# Lesson 15 — Regularization: Preventing Overfitting in Neural Networks

## Goal
Learn every major technique for preventing a neural network from memorizing
training data. These techniques are used in every production model.

## Prerequisites
Lesson 14 — Optimization

## After This Lesson You Will Be Able To
- Apply dropout, L2 regularization, batch normalization correctly
- Diagnose whether a model is overfitting
- Combine regularization techniques appropriately
- Understand what batch normalization actually does to the gradient flow

---

## The Overfitting Problem in Neural Networks

Neural networks are universal function approximators — given enough capacity,
they can memorize any training set. This is a feature and a bug.

```
Small dataset, large model:
  Training loss:   0.001   ← memorized
  Validation loss: 2.340   ← learned nothing useful

You need regularization: techniques that reduce variance without increasing bias too much.
```

---

## L2 Weight Decay — Penalize Large Weights

```
Regularized loss = original loss + λ × Σ wᵢ²

Effect: gradients are increased by 2λw → weights are pulled toward zero
Large weights are heavily penalized → model stays "simple"
```

```python
import torch.optim as optim

# In PyTorch: weight_decay is L2 regularization coefficient (λ)
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
# weight_decay=1e-2 means λ=0.01

# Note: AdamW applies weight decay correctly (multiplies weight, not gradient)
# Adam with weight_decay applies it incorrectly (to the gradient, not weight)
# Use AdamW for transformers and generally when you need weight decay
```

**Why "weight decay"?**
Each step: w ← w × (1 - lr × 2λ) - lr × gradient.
The factor (1 - lr × 2λ) < 1 decays the weight slightly each step → weight decay.

### Watch the Decay Happen — L2 vs. L1, Side by Side

Isolate just the regularization term (pretend the data-driven gradient is momentarily
zero) and watch three weights of different sizes decay over one step, with `lr=0.1, λ=0.1`:

```
L2 penalty gradient = 2λw           (proportional to the weight's own size)
L1 penalty gradient = λ·sign(w)     (a FIXED amount, regardless of size)

               L2 update: w ← w×(1 - lr·2λ) = w×0.98        L1 update: w ← w - lr·λ = w - 0.01
  w=0.500  →   0.500 × 0.98 = 0.4900                          0.500 - 0.01 = 0.4900
  w=0.050  →   0.050 × 0.98 = 0.0490                          0.050 - 0.01 = 0.0400
  w=0.005  →   0.005 × 0.98 = 0.0049                          0.005 - 0.01 = -0.0050 → snapped to 0.0000
```

Watch what happens to the smallest weight (`0.005`): **L2 shrinks it toward zero but
never gets there** — it's always some fraction of what it was, forever approaching
but never touching zero. **L1 subtracts a constant amount every step**, so a weight
that's already small gets pushed straight through zero — and the optimizer (using a
proximal/soft-threshold step, which is what `Lasso` actually does under the hood)
clips it to exactly `0.0` rather than letting it flip sign.

**This single difference is the entire reason L1 produces sparse models and L2
doesn't.** L2 ("ridge") keeps every feature a little bit, just shrunk. L1 ("lasso")
deletes features outright — some weights become *exactly* zero, which is why L1 is
used for automatic feature selection and L2 is used for general-purpose "keep the
model simple" shrinkage.

```python
import numpy as np
from sklearn.linear_model import Ridge, Lasso

X = np.random.randn(200, 20)
true_w = np.array([5, -3, 0, 0, 0, 2] + [0]*14)   # only 3 features actually matter
y = X @ true_w + np.random.randn(200) * 0.5

ridge = Ridge(alpha=1.0).fit(X, y)
lasso = Lasso(alpha=0.1).fit(X, y)

print("Ridge non-zero weights:", np.sum(np.abs(ridge.coef_) > 1e-6))  # 20 — all kept, just shrunk
print("Lasso non-zero weights:", np.sum(np.abs(lasso.coef_) > 1e-6))  # ~3 — matches true_w's support
```

---

## Dropout — Random Deactivation

Dropout randomly sets a fraction p of neurons to zero during each training step.

```
Without dropout (training step):
  [1.2, 3.4, 5.6, 2.1]  → next layer

With dropout (p=0.5):
  [1.2, 0.0, 5.6, 0.0]  → next layer (dropped 2 neurons randomly)
  [0.0, 3.4, 5.6, 0.0]  → next step (different neurons dropped)
  [1.2, 3.4, 0.0, 2.1]  → next step
```

**Why it works:**
- Forces each neuron to learn independently (can't rely on others)
- Effectively trains an ensemble of 2^n subnetworks (n = number of neurons)
- Reduces co-adaptation between neurons

**At inference:** dropout is turned off. All neurons active.
Weights are scaled by (1-p) to compensate (or use inverted dropout in training).

```python
import torch.nn as nn

class DropoutNet(nn.Module):
    def __init__(self, dropout_rate=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),   # drop 50% of neurons during training
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.net(x)

model = DropoutNet(dropout_rate=0.5)

# CRITICAL: must switch between train and eval mode
model.train()   # dropout is ON
output = model(X_train_batch)

model.eval()    # dropout is OFF
with torch.no_grad():
    predictions = model(X_test)  # all neurons active
```

**Typical dropout rates:**
- 0.5 for fully-connected layers (original Hinton paper)
- 0.1–0.3 for convolutional layers (rarely used in CNNs)
- 0.0–0.3 for transformer layers (smaller rates with large models)

---

## Batch Normalization — More Than Regularization

Batch normalization normalizes the input to each layer:

```
For each mini-batch at layer l:
  μ_B = mean of pre-activations in batch
  σ²_B = variance of pre-activations in batch
  
  x̂ = (x - μ_B) / √(σ²_B + ε)   ← normalize to mean=0, var=1
  y = γ × x̂ + β                   ← scale and shift (learned parameters γ, β)
```

**Why it works (multiple benefits):**

```
1. FASTER TRAINING
   Normalizes inputs to each layer → consistent scale → larger learning rates possible
   ResNets with BatchNorm train 5-10× faster than without

2. IMPLICIT REGULARIZATION
   Adding batch statistics introduces noise into the signal
   Acts like a weak form of dropout → less overfitting

3. REDUCES SENSITIVITY TO INITIALIZATION
   Without BatchNorm: bad initialization → dead neurons, slow training
   With BatchNorm: layer normalization "fixes" bad initializations automatically

4. REDUCES INTERNAL COVARIATE SHIFT
   As earlier layers update, distribution of their outputs shifts
   Later layers have to re-learn their mapping → BatchNorm stabilizes this
```

```python
class BatchNormNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 256),
            nn.BatchNorm1d(256),   # normalize AFTER linear, BEFORE activation
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.net(x)
```

**BatchNorm at inference:**
BatchNorm uses batch statistics during training.
At inference, single samples don't have a batch mean/std.
Solution: track running mean/std during training, use those at inference.
This is handled automatically when you call `model.eval()`.

### Layer Normalization — BatchNorm for Sequences

```python
# LayerNorm normalizes across features (instead of across batch)
# Does NOT depend on batch size → works for single samples, for sequences
# Used in Transformers (instead of BatchNorm)
nn.LayerNorm(256)   # normalizes the 256 features of each token/sample
```

---

## Data Augmentation — More Data for Free

The best regularization is more diverse training data.
Data augmentation creates synthetic training examples from existing ones.

```python
from torchvision import transforms

# For image data
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),    # flip randomly
    transforms.RandomRotation(degrees=15),     # rotate ±15°
    transforms.RandomCrop(32, padding=4),      # random crop with padding
    transforms.ColorJitter(brightness=0.2,     # random color change
                           contrast=0.2,
                           saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Test transform: only normalize (no augmentation!)
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
```

**CutMix and Mixup** — advanced augmentation:
```python
# Mixup: blend two images and their labels
def mixup_batch(X, y, alpha=0.2):
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(X.size(0))
    mixed_X = lam * X + (1 - lam) * X[idx]
    mixed_y = lam * y + (1 - lam) * y[idx]
    return mixed_X, mixed_y
```

---

## Early Stopping — Stop Before Overfitting

```python
class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.001):
        self.patience  = patience
        self.min_delta = min_delta
        self.counter   = 0
        self.best_loss = float('inf')
        self.should_stop = False

    def step(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True

# Training loop
early_stop = EarlyStopping(patience=10)
for epoch in range(max_epochs):
    train_loss = train_one_epoch(model)
    val_loss   = evaluate(model)

    early_stop.step(val_loss)
    if early_stop.should_stop:
        print(f"Early stopping at epoch {epoch}")
        break
```

---

## Which Regularization to Use When

| Technique | When to Use | When to Avoid |
|---|---|---|
| L2 weight decay | Always — low cost, always helps | Large λ can underfit |
| Dropout | Fully-connected layers, large models | CNNs (use BatchNorm instead), tiny models |
| BatchNorm | All deep nets, CNNs | Small batch sizes (<8), sequences (use LayerNorm) |
| LayerNorm | Transformers, RNNs, variable sequences | Fixed batch sizes where BatchNorm is fine |
| Data augmentation | When original dataset is small | When augmentations don't reflect real variation |
| Early stopping | Always — free and effective | — |

**Standard recipe for a new neural network:**
1. AdamW optimizer (has weight decay built in)
2. BatchNorm after linear/conv layers
3. Dropout (0.1–0.5) on large fully-connected layers
4. Early stopping on validation loss
5. Data augmentation if working with images

---

## Summary

- L2 weight decay: penalizes large weights proportionally (2λw) → shrinks everything, never hits exact zero
- L1 (Lasso): penalizes by a constant amount (λ·sign(w)) → pushes unhelpful weights to exactly zero → automatic feature selection
- Dropout: randomly zero out neurons → forces independent learning → ensemble effect
- BatchNorm: normalize layer inputs → faster training, implicit regularization
- LayerNorm: same idea but over features, not batch → used in transformers
- Data augmentation: create more diverse training data synthetically
- Early stopping: free validation-based regularization
- Always use `model.train()` and `model.eval()` — batch norm and dropout behave differently!

---

## Check Your Understanding — Q&A

### Q1. You forget to call `model.eval()` during validation. How does this affect results?

**Answer:** Dropout is still active (randomly zeroing neurons) and BatchNorm uses batch
statistics instead of running mean/std. Both introduce randomness and noise into predictions.
Validation loss will be higher than it should be (and noisy across evaluations).
You might conclude the model is overfitting when it's actually performing well —
just evaluated incorrectly. Always call `model.eval()` before any evaluation and
`model.train()` before training resumes.

---

### Q2. BatchNorm is said to reduce internal covariate shift. What does that mean?

**Answer:** As earlier layers update during training, the distribution of their output
changes — the inputs to later layers shift. Later layers continuously need to adapt to
these shifting inputs. BatchNorm standardizes inputs at each layer to mean=0, var=1
(then rescales with learned γ, β). This keeps the input distribution stable regardless
of what earlier layers are doing → later layers see consistent distributions → training
is more stable and converges faster.

---

### Q3. With a batch size of 2, BatchNorm gives terrible results. Why?

**Answer:** BatchNorm computes mean and variance over the mini-batch. With batch size 2,
these statistics are extremely noisy — the mean and std of 2 samples don't approximate
the true distribution. BatchNorm needs sufficient batch size (typically ≥ 32) to compute
reliable statistics. For small batches or sequences where batch size varies: use LayerNorm
(normalizes over features) or GroupNorm instead.

---

### Q4. Why does using a higher dropout rate not always lead to better generalization?

**Answer:** High dropout rate (e.g., 0.8) means 80% of neurons are zeroed out each step.
The effective model capacity drops dramatically — the remaining 20% of neurons must learn
everything. This can cause severe underfitting: the model never has enough active neurons to
learn complex patterns. Dropout rate is a regularization hyperparameter that trades off
overfitting vs underfitting. Typical values: 0.1–0.3 for small-medium networks, 0.5 for
large fully-connected layers. Always tune empirically.

---

## Hands-On Practice Tasks

### Task — Run the Code, Break It, Fix It

Every code block in this lesson should be run on your machine. For this lesson:

1. **Copy each major code example and run it** — observe the output numbers and shapes.
2. **Break it on purpose** — remove the `zero_grad()` call, change the activation, remove normalization. 
   What happens to the loss curve? This is how you build deep intuition.
3. **Modify the architecture** — add a layer, double the hidden size, change the activation.
   Does performance improve or degrade? Why?
4. **Log your experiments** — keep a text file noting: what you changed, what happened, why.
   This habit is what separates top engineers from average ones.

### Concrete Challenge

The following challenge applies the specific concepts of this lesson in a way
that forces you to think, not just copy-paste:

**Write from memory, without looking at the lesson:**
1. Open a blank Python file
2. Implement the key algorithm/class from this lesson from scratch
3. Test it on a small synthetic dataset
4. Compare your output to sklearn/PyTorch's output for the same data

If you can do this, you understand the lesson. If you can't, reread the relevant sections
until you can write it from memory.

## What Top 1% Engineers Know

The top 1% do not have better memory — they have better intuition from more debugging.
Every time something breaks unexpectedly and you figure out why, that's a lesson that
sticks permanently. Seek out bugs, not just working code.
