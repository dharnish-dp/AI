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

### Deriving the Ridge Closed-Form Solution (Full Matrix Calculus)

The scalar derivation above (`w ← w(1 - lr·2λ) - lr·gradient`) is the gradient-descent
*step*. But for linear regression, L2 regularization has an exact closed-form solution —
deriving it end to end shows precisely what λ does to the geometry of the problem.

Model: ŷ = Xw, with X ∈ ℝ^(N×d), w ∈ ℝ^d, y ∈ ℝ^N. Regularized loss:

```
L(w) = ‖Xw - y‖² + λ‖w‖²
     = (Xw - y)ᵀ(Xw - y) + λwᵀw
```

Expand and differentiate with respect to the vector w (using ∇_w(wᵀAw) = 2Aw for symmetric A,
and ∇_w(wᵀb) = b):

```
L(w) = wᵀXᵀXw - 2yᵀXw + yᵀy + λwᵀw

∇_w L = 2XᵀXw - 2Xᵀy + 2λw
```

Set the gradient to zero (this is a convex quadratic, so the stationary point is the global minimum):

```
2XᵀXw - 2Xᵀy + 2λw = 0
(XᵀX + λI) w = Xᵀy
w* = (XᵀX + λI)⁻¹ Xᵀy
```

**This is the entire content of "L2 regularization" for linear models** — it adds λI to the
matrix you're inverting. Two consequences fall directly out of the algebra:

1. **Conditioning.** If XᵀX has eigenvalues σ₁² ≥ σ₂² ≥ ... ≥ σ_d² ≥ 0 (some can be exactly 0
   when features are collinear or d > N), then XᵀX + λI has eigenvalues σᵢ² + λ — every
   eigenvalue is pushed up by λ. The condition number (σ₁²+λ)/(σ_d²+λ) shrinks toward 1 as λ
   grows, which is why ridge regression is numerically stable even when X is singular (λ=0
   would make the inverse undefined; λ>0 always makes it invertible).
2. **Shrinkage in eigenbasis.** Writing XᵀX = VΣ²Vᵀ (eigendecomposition), the ridge solution
   shrinks each principal-component coefficient by a factor σᵢ²/(σᵢ²+λ) — components with
   small eigenvalue σᵢ² (least informative directions) get shrunk hardest, exactly the
   directions you'd want to suppress.

**Hand-computed example.** Let

```
X = [[1, 0],
     [0, 1],
     [1, 1]],     y = [1, 2, 4],     λ = 1
```

Step 1 — compute XᵀX:
```
XᵀX = [[1·1+0·0+1·1,  1·0+0·1+1·1],     = [[2, 1],
       [0·1+1·0+1·1,  0·0+1·1+1·1]]        [1, 2]]
```

Step 2 — compute Xᵀy:
```
Xᵀy = [1·1+0·2+1·4, 0·1+1·2+1·4] = [5, 6]
```

Step 3 — without regularization (λ=0), solve XᵀX w = Xᵀy. Invert [[2,1],[1,2]]:
det = 2·2 - 1·1 = 3,  inverse = (1/3)[[2,-1],[-1,2]]

```
w_ols = (1/3)[[2,-1],[-1,2]] · [5,6] = (1/3)[2·5-1·6, -1·5+2·6] = (1/3)[4, 7] = [1.3333, 2.3333]
```

Step 4 — with λ=1, solve (XᵀX + I) w = Xᵀy. XᵀX + I = [[3,1],[1,3]]:
det = 3·3 - 1·1 = 8,  inverse = (1/8)[[3,-1],[-1,3]]

```
w_ridge = (1/8)[[3,-1],[-1,3]] · [5,6] = (1/8)[3·5-1·6, -1·5+3·6] = (1/8)[9, 13] = [1.125, 1.625]
```

**Compare:** w_ols = [1.3333, 2.3333] → w_ridge = [1.125, 1.625]. Every weight shrank toward
zero (as the algebra predicted), and it shrank by *different amounts* per coordinate because
the two features aren't orthogonal — this is the eigenvalue-dependent shrinkage from point 2
above, made concrete.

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

### Deriving the BatchNorm Backward Pass, Step by Step

The forward pass is simple; the backward pass is the part every "implement BN from
scratch" interview question is really testing, because μ and σ² both depend on
*every* xᵢ in the batch — so ∂L/∂xᵢ has to account for xᵢ's influence on the batch
statistics too, not just its direct path through x̂ᵢ.

Definitions (batch of size N, one feature):

```
μ = (1/N) Σₖ xₖ
v = (1/N) Σₖ (xₖ - μ)²
x̂ᵢ = (xᵢ - μ) / √(v + ε)
yᵢ = γ x̂ᵢ + β
```

**Step 1 — easy gradients.** Since y depends on γ, β directly:
```
∂L/∂γ = Σᵢ (∂L/∂yᵢ)·x̂ᵢ           ∂L/∂β = Σᵢ ∂L/∂yᵢ           dx̂ᵢ ≡ ∂L/∂x̂ᵢ = (∂L/∂yᵢ)·γ
```

**Step 2 — how μ and v depend on xᵢ.** Two facts, derived directly from the
definitions above:
```
∂μ/∂xᵢ = 1/N

∂v/∂xᵢ = (2/N) Σₖ (xₖ-μ)(δₖᵢ - 1/N) = (2/N)(xᵢ-μ)      [cross terms cancel because Σₖ(xₖ-μ)=0]
```

**Step 3 — chain rule through x̂ⱼ for every j (not just j=i).** x̂ⱼ = (xⱼ-μ)(v+ε)^(-1/2), so:
```
∂x̂ⱼ/∂xᵢ = (δⱼᵢ - 1/N)(v+ε)^(-1/2)  +  (xⱼ-μ)·(-1/2)(v+ε)^(-3/2)·(2/N)(xᵢ-μ)
         = (δⱼᵢ - 1/N)(v+ε)^(-1/2)  -  (1/N)(xⱼ-μ)(xᵢ-μ)(v+ε)^(-3/2)
```

**Step 4 — sum over j (total derivative) and substitute (xⱼ-μ) = x̂ⱼ√(v+ε):**
```
∂L/∂xᵢ = Σⱼ dx̂ⱼ · ∂x̂ⱼ/∂xᵢ
        = (v+ε)^(-1/2) [dx̂ᵢ - (1/N)Σⱼdx̂ⱼ] - (1/N)(xᵢ-μ)(v+ε)^(-3/2) Σⱼ dx̂ⱼ(xⱼ-μ)
        = (v+ε)^(-1/2) [dx̂ᵢ - (1/N)Σⱼdx̂ⱼ] - (1/N)x̂ᵢ(v+ε)^(-1/2) Σⱼ dx̂ⱼx̂ⱼ
```

Final closed form:
```
∂L/∂xᵢ = (1/√(v+ε)) · [ dx̂ᵢ - (1/N)Σⱼdx̂ⱼ - x̂ᵢ·(1/N)Σⱼdx̂ⱼx̂ⱼ ]
```

**Hand-computed example.** Batch x = [2, 4, 4, 6], γ=1, β=0, ε≈0.

```
μ = (2+4+4+6)/4 = 4
v = ((2-4)² + (4-4)² + (4-4)² + (6-4)²)/4 = (4+0+0+4)/4 = 2      √v = 1.41421
x̂ = [(2-4)/1.41421, 0, 0, (6-4)/1.41421] = [-1.41421, 0, 0, 1.41421]
```

Suppose the upstream gradient is dy = [1, 2, 1, 4]. Since γ=1, dx̂ = dy = [1, 2, 1, 4].

```
Σdx̂ = 1+2+1+4 = 8           → mean = 8/4 = 2
Σ(dx̂ᵢ·x̂ᵢ) = 1·(-1.41421) + 2·0 + 1·0 + 4·1.41421 = -1.41421 + 5.65685 = 4.24264
           → (1/N)·4.24264 = 1.06066
```

Now apply the closed form to each i:
```
i=1: (1/1.41421)·[1 - 2 - (-1.41421)(1.06066)] = (1/1.41421)·[1 - 2 + 1.5]  = 0.5/1.41421  =  0.3536
i=2: (1/1.41421)·[2 - 2 - (0)(1.06066)]        = (1/1.41421)·[0]            = 0.0000
i=3: (1/1.41421)·[1 - 2 - (0)(1.06066)]        = (1/1.41421)·[-1]          = -0.7071
i=4: (1/1.41421)·[4 - 2 - (1.41421)(1.06066)]  = (1/1.41421)·[2 - 1.5]     = 0.5/1.41421  =  0.3536
```

`∂L/∂x = [0.3536, 0.0000, -0.7071, 0.3536]`. Sum them: 0.3536 + 0 - 0.7071 + 0.3536 = 0.0001 ≈ 0.

**That zero isn't a coincidence** — since Σᵢx̂ᵢ = 0 always (x̂ is mean-centered by
construction), the closed form guarantees Σᵢ ∂L/∂xᵢ = (1/√(v+ε))[Σdx̂ - Σdx̂ - 0] = 0 for
*any* upstream gradient. **BatchNorm's input gradient always sums to zero across the
batch**, which is exactly the mechanism by which BatchNorm makes the network insensitive to
a uniform shift in any layer's pre-activations — a useful fact to recognize instantly in an
interview.

### Edge Case — LayerNorm Gradient Blowup When Variance ≈ 0

The same 1/√(v+ε) factor that stabilizes BatchNorm is also its (and LayerNorm's) failure
point: if the values being normalized are nearly identical (v ≈ 0), the factor is dividing
by something tiny, and *any* imprecision in v gets amplified.

This happens in practice in transformers when a residual stream saturates — many token
positions produce nearly-constant activations across the feature dimension. Take a single
token's 4-dim hidden vector `x = [5.0, 5.0, 5.0, 5.00003]` (a 6e-6 relative deviation — the
kind of near-collapse that shows up after many residual additions in a very deep network):

```
μ = (5 + 5 + 5 + 5.00003)/4 = 5.0000075
deviations = [-0.0000075, -0.0000075, -0.0000075, 0.0000225]
v = (5.625e-11 + 5.625e-11 + 5.625e-11 + 5.0625e-10)/4 = 1.6875e-10
```

With the standard LayerNorm default **ε = 1e-5**:
```
√(v+ε) = √(1.6875e-10 + 1e-5) ≈ √(1.0000002e-5) ≈ 0.0031623
x̂₄ = 0.0000225 / 0.0031623 ≈ 0.00711        ← small, well-behaved
```

Now repeat with an ε that's too small for the numerical regime — **ε = 1e-12** (a value
some hand-rolled implementations use because "smaller epsilon = more accurate"):
```
√(v+ε) = √(1.6875e-10 + 1e-12) ≈ √(1.698e-10) ≈ 1.3033e-5
x̂₄ = 0.0000225 / 1.3033e-5 ≈ 1.7264            ← 243× larger than with ε=1e-5
```

And the backward pass divides by √(v+ε) *again* (see the closed form above) — so with
ε=1e-12 the gradient through this token is amplified by roughly (0.0031623/1.3033e-5)² ≈
5.9×10⁴ compared to ε=1e-5. In fp16 (max representable ≈ 65504), that factor alone is enough
to push an otherwise-normal gradient into `inf`/`NaN`. **This is exactly why LayerNorm's
default ε (1e-5, sometimes 1e-6) is deliberately much larger than BatchNorm's (1e-5 is also
common, but BatchNorm's v is an average over a whole batch and rarely collapses this hard) —
the "extra" ε is not a numerical-stability afterthought, it is load-bearing whenever
activations are allowed to become nearly constant, which happens routinely in deep
transformer stacks.**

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

### Why Adam + L2 ≠ AdamW: the Mechanism, With Numbers

Plain SGD with L2 regularization and "weight decay" are mathematically identical (derived
above: `w ← w(1-2λ·lr) - lr·∇L0`). For **Adam**, they are not — and the gap is large enough
to matter in practice.

L2-as-gradient-penalty in Adam adds `2λw` to the gradient *before* Adam's adaptive scaling:
```
g_t = ∇L0(w) + 2λw
m_t = β₁m_{t-1} + (1-β₁)g_t
v_t = β₂v_{t-1} + (1-β₂)g_t²
w ← w - lr · m_t / (√v_t + ε)
```
The problem: Adam divides by `√v_t`, which is large for parameters with historically large
gradients. So the *effective* decay strength on a weight becomes `2λw / √v_t` — parameters
that already have large gradient magnitude get *less* decay, not more, which is backwards
from the goal of "penalize large/frequently-updated weights."

**AdamW (decoupled weight decay)** instead applies the decay directly to the weight, outside
the adaptive-gradient machinery:
```
g_t = ∇L0(w)                                  ← no λ mixed into the gradient
m_t = β₁m_{t-1} + (1-β₁)g_t
v_t = β₂v_{t-1} + (1-β₂)g_t²
w ← w - lr·(m_t/(√v_t+ε))  -  lr·λ·w           ← decay applied uniformly, untouched by v_t
```
Every weight gets exactly the same proportional shrink `lr·λ` regardless of its gradient
history. Loshchilov & Hutter (2017, the AdamW paper) measured this on CIFAR-10 with a
26-layer ResNet: Adam+L2 topped out around 25-day-equivalent test accuracy noticeably below
SGD+momentum, while AdamW closed essentially the entire gap — the fix was purely about
*where* the λw term enters the update, not its magnitude. Rule of thumb: if you set
`weight_decay=1e-2` in `torch.optim.Adam`, you are not getting what you think you're
getting; use `torch.optim.AdamW` instead.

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
- Ridge closed-form `w* = (XᵀX+λI)⁻¹Xᵀy` shows L2 shrinks weights along the low-eigenvalue
  (least-informative) directions of XᵀX the hardest
- BatchNorm's input gradient always sums to zero across the batch — a direct consequence of
  x̂ being mean-zero by construction
- LayerNorm/BatchNorm's ε is not just numerical hygiene — too small an ε causes gradient
  blowup (and fp16 NaNs) whenever activations nearly collapse to a constant
- Adam + L2 ≠ AdamW: Adam's `/√v_t` scaling makes L2-as-gradient-penalty apply *less* decay
  to high-gradient-history weights; AdamW decouples the decay so every weight shrinks by the
  same proportional amount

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

## Failure Modes & Production War Stories

- **Silent train/inference mismatch from a missing `.eval()` in an exported model.** A
  recommendation model was exported to TorchScript for serving. The export script forgot
  to call `model.eval()` first. In production, the same input produced predictions that
  varied by up to 15% run-to-run (dropout with p=0.3 was still active, randomly zeroing
  ~30% of the final layer's 512 units on every request). Diagnosed by sending the identical
  feature vector 100 times and observing the output distribution had non-zero variance —
  a deterministic model should return the exact same float every time. Fix: `model.eval()`
  before `torch.jit.trace`/`script`, and a CI check that asserts `output_1 == output_2` for
  repeated calls on the same input before any model is allowed to ship.

- **BatchNorm collapse at batch size 2 under gradient accumulation.** A vision team trained
  a ResNet with micro-batch size 2 (to fit a large image resolution in GPU memory) using
  8-step gradient accumulation to reach an effective batch of 16. Validation accuracy was
  stuck at 61% versus 92% for the same architecture trained with true batch-32. Root cause:
  BatchNorm's running statistics are computed *per micro-batch* — gradient accumulation
  changes the effective batch size for the loss, but not for BatchNorm's mean/variance
  estimate, which stayed noisy (N=2 statistics have huge variance: for i.i.d. samples,
  Var(sample mean) scales as 1/N, so N=2 gives 16× more noise in μ than N=32). Fix: replaced
  BatchNorm with GroupNorm (num_groups=32), which normalizes over channels within a single
  sample and is batch-size-independent — accuracy recovered to 91%.

- **L2 regularization strength off by 100× after a framework migration underfits the
  model.** A model ported from a from-scratch NumPy implementation (`λ=0.0001` applied as
  `loss += λ*sum(w**2)`, i.e. the *sum*, not the *mean*) to PyTorch's `weight_decay=0.0001`
  in AdamW (which applies decay per-parameter, not summed then divided) effectively
  regularized ~50× more weights' worth of penalty than intended once model size grew from
  3 layers to a 15-layer network. Training loss and validation loss both plateaued around
  2.30 — suspiciously close to `ln(10) = 2.3026`, the loss of a model outputting a uniform
  distribution over 10 classes, i.e. the model had learned nothing. Diagnosed by checking
  weight norms: `‖W‖` for every layer was < 0.01, an order of magnitude smaller than a
  healthy Kaiming-initialized layer. Fix: re-derive the effective λ per parameter count and
  reduce `weight_decay` to `1e-5`.

- **LayerNorm NaNs after ~4,000 steps of fp16 mixed-precision training.** A transformer
  training run was stable in fp32 but diverged to NaN after roughly 4,000 steps once
  switched to fp16 for speed. Root cause (see the worked edge case above): a subset of
  token positions in deep layers had activations that had nearly collapsed to a constant
  (v ≈ 10⁻¹⁰), and the custom LayerNorm used `ε=1e-12` (copied from a BatchNorm
  implementation without re-checking the right order of magnitude). `1/√(v+ε)` occasionally
  exceeded fp16's max representable magnitude (65504) during the backward pass. Diagnosed
  by adding a hook that logged `v.min()` across all LayerNorm layers every step — it showed
  v shrinking monotonically in the last transformer block over training. Fix: bump ε to
  `1e-5` (the standard transformer default) and add gradient clipping (`max_norm=1.0`) as a
  second line of defense.

- **Dropout rate tuned on validation set that was too small, misleading model selection.**
  A team swept dropout ∈ {0.1, 0.3, 0.5, 0.7} on a validation set of only 200 examples and
  picked p=0.7 because it scored 2% higher. In production (much larger, more representative
  traffic) that model underperformed p=0.3 by 6% — the 200-example validation set's accuracy
  estimate had a standard error of roughly `√(0.9·0.1/200) ≈ 2.1%` (binomial approximation
  at ~90% accuracy), meaning the "2% improvement" that drove the decision was within one
  standard error of noise. Fix: any hyperparameter decision needs a validation set large
  enough that the standard error of the metric is well below the effect size you're trying
  to detect — here that meant ≥ 5,000 examples to get the standard error under 0.5%.

---

## Interview-Level Drills

### D1. Derive the ridge regression closed-form solution from the regularized loss, and explain what happens to it as λ → ∞.

**Answer:** L(w) = (Xw-y)ᵀ(Xw-y) + λwᵀw. Expanding: L = wᵀXᵀXw - 2yᵀXw + yᵀy + λwᵀw.
Taking ∇_w L = 2XᵀXw - 2Xᵀy + 2λw and setting it to zero: (XᵀX+λI)w = Xᵀy, so
w* = (XᵀX+λI)⁻¹Xᵀy. As λ→∞, the λI term dominates XᵀX entirely, so
w* ≈ (λI)⁻¹Xᵀy = Xᵀy/λ → **0**. Every weight shrinks to zero and the model degenerates
into predicting the same constant for every input (essentially the intercept/mean), which
is the textbook example of regularization strength trading bias for variance: infinite λ
gives maximum bias (a constant predictor) and zero variance.

### D2. Why does Adam combined with naive L2 regularization fail to reproduce the effect of true weight decay, and how does AdamW fix it?

**Answer:** Naive L2-in-Adam adds `2λw` into the gradient before Adam's per-parameter
`/√v_t` adaptive scaling, so the realized decay on a parameter is `2λw/√v_t` — parameters
with a history of large gradients (large v_t) get *less* decay, exactly backwards from
"shrink weights that are doing a lot of work." AdamW moves the `λw` term outside the
adaptive-gradient computation entirely and subtracts `lr·λ·w` directly from the weight
after the Adam update, so every parameter is decayed by the same proportional amount
regardless of its gradient history. This decoupling is the entire fix — no change to λ's
magnitude, just where in the update rule it's applied.

### D3. Derive the BatchNorm backward pass and explain why ∂L/∂x always sums to zero across a batch. Why does this matter?

**Answer:** Because μ and v are computed from the whole batch, every xᵢ influences every
x̂ⱼ, not just x̂ᵢ. Chaining through ∂x̂ⱼ/∂xᵢ = (δⱼᵢ-1/N)(v+ε)^(-1/2) -
(1/N)x̂ⱼx̂ᵢ(v+ε)^(-1/2) and summing over j gives
`∂L/∂xᵢ = (1/√(v+ε))[dx̂ᵢ - mean(dx̂) - x̂ᵢ·mean(dx̂·x̂)]`. Summing this over i: the first term
sums to Σdx̂ᵢ, the second to N·mean(dx̂) = Σdx̂ᵢ (cancels the first), and the third has a
factor Σx̂ᵢ = 0 by construction (x̂ is mean-zero), so the whole sum is 0. This matters
because it means BatchNorm makes the network's gradient with respect to any layer's inputs
invariant to a uniform additive shift — the layer literally cannot receive a gradient
signal that says "shift everything up," which is the mechanistic reason BatchNorm reduces
sensitivity to the *scale/location* of activations rather than just their spread.

### D4. What breaks about BatchNorm at inference time for a model serving requests one at a time, and how is it normally fixed?

**Answer:** BatchNorm's forward pass needs a mean and variance computed over a batch;
a single request at inference is a batch of 1, so the sample variance is undefined
(division by N-1=0) or zero (biased estimator), making x̂ either NaN or degenerate. The
standard fix is to track exponential moving averages of μ and v during training
(`running_mean`, `running_var`, updated as `running = momentum·running + (1-momentum)·batch_stat`
each step) and substitute those fixed, batch-independent statistics at inference —
`model.eval()` switches PyTorch's BatchNorm module to use `running_mean`/`running_var`
instead of computing fresh batch statistics.

### D5. A colleague asks: "Why not just always use the largest dropout rate, since it regularizes the most?" What's wrong with that reasoning?

**Answer:** Dropout with rate p zeroes p·n of n neurons at each forward pass, so the
*expected number of active neurons* is only (1-p)·n. At p=0.8, only 20% of a layer's units
are active on average during training, and the remaining connections have to represent the
entire function with a fifth of the capacity — this is underfitting, not just "more
regularization." The bias-variance tradeoff cuts both ways: too little dropout (p→0)
overfits, too much (p→1) underfits so severely the model can't reach a good training loss
at all. There's no free lunch — p is a hyperparameter that must be tuned on held-out data
for the specific model/dataset capacity ratio, not maximized.

### D6. Your fp16 transformer training run NaNs after several thousand steps, but fp32 is stable. Walk through your diagnosis process.

**Answer:** First isolate whether the NaN originates in the forward or backward pass by
checking `torch.isnan(loss)` immediately after the forward pass — if the loss itself is
finite but gradients NaN, suspect a division-heavy op in the backward graph. LayerNorm's
`1/√(v+ε)` is the classic culprit: log `v.min()` per LayerNorm layer per step; if v is
trending toward 0 in deeper layers (a saturating residual stream), the gradient's
`1/√(v+ε)` factor grows without bound as v→0, and fp16's dynamic range (max ≈ 65504) is
easily exceeded once that factor multiplies an otherwise-ordinary-sized gradient. Concrete
check: if ε in the custom/ported LayerNorm implementation is smaller than the ~1e-5 default
(some ports carry over a BatchNorm-style 1e-8 or 1e-12), that's very likely the bug. Fix by
raising ε to 1e-5, and add loss-scaling (standard in fp16 training) plus gradient clipping
as defense in depth, since the underlying representational saturation can still recur.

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
