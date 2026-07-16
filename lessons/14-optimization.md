# Lesson 14 — Optimization: SGD, Adam, and Learning Rate Schedules

## Goal
Understand the optimizers that make training fast and stable. Adam is the default
for neural networks — know why it works better than plain SGD, and when to switch.

## Prerequisites
Lesson 13 — Backpropagation

## After This Lesson You Will Be Able To
- Implement SGD, Momentum, RMSProp, and Adam from scratch
- Explain why Adam converges faster than plain SGD
- Configure learning rate schedulers correctly
- Diagnose optimization problems from loss curves

---

## The Problem with Plain SGD

Vanilla gradient descent updates every weight by the same step size:

```
w ← w - lr × ∂L/∂w

Problems:
1. Different parameters need different step sizes
   (some weights' gradients are tiny, some are large)

2. Gradients are noisy (mini-batch approximation)
   → updates bounce around

3. Learning rate stays constant throughout training
   → too large early (unstable), too small late (slow)

4. Ravines: loss surface is steep in one direction, flat in another
   → SGD oscillates across the steep direction while inching along the flat
```

---

## Convex vs Non-Convex: Why Optimizers Even Need to Be Clever

Linear/logistic regression have **convex** loss surfaces: a single smooth bowl,
one global minimum, no traps. Plain gradient descent always finds it eventually.

```
CONVEX (e.g. linear regression MSE)      NON-CONVEX (e.g. any neural network)

      \        /                          \  /\      /\    /
       \      /                            \/  \    /  \  /\
        \    /                              ↑    \  /    \/  \
         \  /                            local min  \/   local min
          \/                             (not global) ↑
      one global minimum               saddle point (flat in one direction,
      any starting point rolls here    sloped in another — gradient descent
                                        can get stuck here for many steps)
```

Neural network loss surfaces are **non-convex** by construction — stacking
non-linearities (ReLU, sigmoid) between linear layers is exactly what breaks the
single-bowl guarantee. This is *why* this whole lesson exists: plain SGD's fixed
step size handles a bowl fine, but on a bumpy, saddle-riddled surface with
different steepness in different directions, it oscillates, stalls, or gets
trapped. Momentum, RMSProp, and Adam are each a different fix for a different
failure mode of gradient descent on non-convex terrain — which is exactly what
you're training on every time you fit a neural network. (See Lesson 03 for why
saddle points, specifically, are far more common than true local minima once you
have millions of parameters.)

---

## Momentum — Smoothing with History

Momentum accumulates past gradients to smooth updates:

```
v ← β×v + (1-β)×∂L/∂w     (exponential moving average of gradients)
w ← w - lr × v

β = 0.9 (typical) → 90% of previous velocity + 10% of current gradient
```

```
Intuition: Like a ball rolling downhill with momentum.
  In a consistent direction → velocity builds up → moves faster
  Oscillating direction    → velocity cancels out → moves less
  Result: faster descent along long valleys, less bouncing across ravines
```

```python
class SGDMomentum:
    def __init__(self, params, lr=0.01, momentum=0.9):
        self.params   = params
        self.lr       = lr
        self.momentum = momentum
        self.velocity = [np.zeros_like(p) for p in params]

    def step(self, grads):
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.velocity[i] = self.momentum * self.velocity[i] + (1 - self.momentum) * g
            p -= self.lr * self.velocity[i]
```

---

## RMSProp — Adaptive Learning Rate

Different parameters may need different learning rates.
Parameters with consistently large gradients → smaller step.
Parameters with consistently small gradients → larger step.

```
s ← β×s + (1-β)×(∂L/∂w)²    (running average of squared gradients)
w ← w - lr × (∂L/∂w) / √(s + ε)

β = 0.99, ε = 1e-8 (prevents division by zero)
```

```
Intuition:
  Large squared gradient → large s → dividing shrinks the step → prevents overshooting
  Small squared gradient → small s → dividing enlarges the step → accelerates progress

RMSProp adapts the learning rate PER PARAMETER based on recent gradient history.
```

---

## Adam — Adaptive Moment Estimation

Adam combines Momentum (first moment) and RMSProp (second moment):

```
m ← β₁×m + (1-β₁)×g            (momentum: exponential average of gradients)
v ← β₂×v + (1-β₂)×g²           (RMSProp: exponential average of squared gradients)

m̂ = m / (1 - β₁ᵗ)              (bias correction: m starts at 0, corrects for early steps)
v̂ = v / (1 - β₂ᵗ)              (bias correction)

w ← w - lr × m̂ / (√v̂ + ε)

Default hyperparameters (almost never need to change):
  β₁ = 0.9    (momentum decay)
  β₂ = 0.999  (squared gradient decay)
  ε  = 1e-8   (numerical stability)
  lr = 3e-4 or 1e-3 (this IS worth tuning)
```

```python
class Adam:
    def __init__(self, params, lr=3e-4, beta1=0.9, beta2=0.999, eps=1e-8):
        self.params = params
        self.lr     = lr
        self.beta1  = beta1
        self.beta2  = beta2
        self.eps    = eps
        self.m      = [np.zeros_like(p) for p in params]
        self.v      = [np.zeros_like(p) for p in params]
        self.t      = 0

    def step(self, grads):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * g**2

            m_hat = self.m[i] / (1 - self.beta1**self.t)
            v_hat = self.v[i] / (1 - self.beta2**self.t)

            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
```

### Watch Adam Take Two Steps, By Hand

One weight, `w=1.0`, `lr=0.1`, default `β₁=0.9, β₂=0.999, ε=1e-8`.
Suppose the gradient is `0.6` on step 1 and `0.4` on step 2 (it's shrinking —
we're getting close, which is exactly when adaptive scaling starts to matter).

```
STEP 1 (t=1), g=0.6
  m = 0.9×0 + 0.1×0.6        = 0.0600
  v = 0.999×0 + 0.001×0.6²   = 0.000360

  bias-corrected:
  m̂ = 0.0600 / (1 - 0.9¹)   = 0.0600 / 0.1   = 0.600
  v̂ = 0.000360 / (1 - 0.999¹) = 0.000360/0.001 = 0.360

  update = lr × m̂ / (√v̂ + ε) = 0.1 × 0.600 / (0.600 + ε) = 0.1 × 1.000 = 0.1000
  w ← 1.0000 - 0.1000 = 0.9000

STEP 2 (t=2), g=0.4
  m = 0.9×0.0600 + 0.1×0.4      = 0.0940
  v = 0.999×0.000360 + 0.001×0.4² = 0.0005196

  bias-corrected:
  m̂ = 0.0940 / (1 - 0.9²)  = 0.0940 / 0.19   = 0.4947
  v̂ = 0.0005196 / (1 - 0.999²) = 0.0005196/0.001999 = 0.2599

  update = 0.1 × 0.4947 / (√0.2599 + ε) = 0.1 × 0.4947 / 0.5098 = 0.0970
  w ← 0.9000 - 0.0970 = 0.8030
```

Look at what just happened without you telling Adam anything: the raw gradient
*shrank* from 0.6 to 0.4 (a 33% drop), but the actual step size barely changed
(0.1000 → 0.0970, a 3% drop). That's the `v̂` term acting as a per-parameter
speed limiter — it "remembers" that this weight has been getting sizeable
gradients and refuses to let the step collapse just because the latest gradient
sample happened to be smaller. This is the mechanism, not a metaphor, behind
"Adam adapts the learning rate per parameter."

```python
w, m, v = 1.0, 0.0, 0.0
lr, b1, b2, eps = 0.1, 0.9, 0.999, 1e-8
for t, g in enumerate([0.6, 0.4], start=1):
    m = b1*m + (1-b1)*g
    v = b2*v + (1-b2)*g**2
    m_hat = m / (1 - b1**t)
    v_hat = v / (1 - b2**t)
    w -= lr * m_hat / (v_hat**0.5 + eps)
    print(f"step {t}: w={w:.4f}")   # step 1: w=0.9000   step 2: w=0.8030 — matches by hand
```

### Why Adam Wins by Default

```
1. Momentum: smooths noisy gradients → stable training
2. Adaptive per-parameter learning rates: handles different gradient scales automatically
3. Bias correction: works well from the very first step (not just after warmup)
4. Insensitive to hyperparameters: β₁, β₂, ε rarely need tuning
5. Works well on sparse gradients (useful in NLP where most words are rare)
```

---

## PyTorch Optimizers

```python
import torch.optim as optim

# Adam — default for neural networks
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# AdamW — Adam with weight decay fix (BETTER default for transformers)
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

# SGD + Momentum — used in some computer vision tasks (ResNet, etc.)
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9,
                      weight_decay=1e-4, nesterov=True)

# Training loop
for batch_X, batch_y in dataloader:
    optimizer.zero_grad()         # 1. clear old gradients
    output = model(batch_X)       # 2. forward pass
    loss = criterion(output, batch_y)  # 3. compute loss
    loss.backward()               # 4. backprop (compute gradients)
    optimizer.step()              # 5. update weights
```

---

## Learning Rate Schedules

The optimal learning rate changes during training:
- Early: large lr → explore widely → find general direction
- Late: small lr → fine-tune → converge precisely

### Constant Decay Schedules

```python
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR, OneCycleLR

# Step decay: multiply lr by gamma every step_size epochs
scheduler = StepLR(optimizer, step_size=30, gamma=0.1)
# lr starts at 0.01
# After 30 epochs: lr = 0.001
# After 60 epochs: lr = 0.0001

# Cosine annealing: smooth decrease following cosine curve
scheduler = CosineAnnealingLR(optimizer, T_max=100)
# Popular for CV tasks: lr follows cosine from lr_max down to lr_min

# One Cycle: warmup → peak → cooldown (best for fast convergence)
scheduler = OneCycleLR(optimizer, max_lr=0.01,
                       steps_per_epoch=len(dataloader),
                       epochs=50)
# Used in fast.ai — often reaches great results in 1/5 the epochs of cosine
```

### Warmup + Cosine (The Transformer Standard)

```python
# Used in BERT, GPT, and most transformer models
from transformers import get_cosine_schedule_with_warmup

num_training_steps = len(dataloader) * num_epochs
num_warmup_steps   = int(0.1 * num_training_steps)   # warmup for 10%

scheduler = get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps=num_warmup_steps,
    num_training_steps=num_training_steps
)

# Schedule:
# Warmup phase: lr increases linearly from 0 to max_lr
# Cosine phase: lr decreases following cosine from max_lr to 0
```

```
lr
 |         ╭─────────╮
 |        /           \
 |       /             \
 |      /               \
 | ────/                 \──────
 +──────────────────────────→ steps
  warmup    cosine decay
```

### How to Use in Training Loop

```python
for epoch in range(num_epochs):
    model.train()
    for batch_X, batch_y in dataloader:
        optimizer.zero_grad()
        loss = criterion(model(batch_X), batch_y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # safety
        optimizer.step()
        scheduler.step()   # update lr every step (for OneCycleLR, per-step)
    # scheduler.step()   # some schedules update per epoch — check the docs!
```

---

## Choosing the Right Optimizer

| Scenario | Recommended Optimizer |
|---|---|
| Neural networks (general) | AdamW, lr=1e-3 |
| Transformers (BERT, GPT) | AdamW + warmup + cosine schedule |
| Computer vision (ResNets) | SGD + Momentum, lr=0.1, cosine decay |
| RNNs, LSTMs | Adam or SGD with gradient clipping |
| Classical ML (not neural) | Not applicable — use sklearn |
| Quick experimentation | Adam, lr=3e-4 (the "default Adam lr") |

---

## Diagnosing Optimization Problems

```
PROBLEM: Loss oscillates wildly
CAUSE:   Learning rate too high
FIX:     Reduce lr by 10×

PROBLEM: Loss decreases very slowly / plateaus early
CAUSE:   Learning rate too low, or poor initialization
FIX:     Increase lr, or use warmup schedule

PROBLEM: Loss is NaN
CAUSE:   Exploding gradients, or log(0) in loss
FIX:     Gradient clipping, check for NaN in inputs

PROBLEM: Loss decreases but then suddenly spikes
CAUSE:   Learning rate too high, or bad mini-batch
FIX:     Reduce lr, add lr scheduler, check data

PROBLEM: Training loss good, val loss still high (after many epochs)
CAUSE:   Overfitting (not an optimization problem — a generalization problem)
FIX:     Regularization, more data, early stopping
```

---

## Summary

- Neural net loss surfaces are non-convex (saddle points, multiple local minima) — that's *why* fancier optimizers exist at all
- Plain SGD: slow, bouncy, doesn't adapt to parameter scale
- Momentum: adds velocity to smooth gradient updates
- RMSProp: adaptive per-parameter learning rates (divide by √avg_sq_grad)
- Adam = Momentum + RMSProp + bias correction → most robust default
- AdamW = Adam + proper weight decay → preferred for transformers
- Learning rate schedule: warmup → cosine decay is the transformer standard
- Gradient clipping: safety net against exploding gradients

---

## Check Your Understanding — Q&A

### Q1. Why does Adam have a bias correction step (dividing by 1 - β^t)?

**Answer:** The moment estimates m and v are initialized to zero. Early in training (small t),
they are heavily biased toward zero: m₁ = (1-β₁)×g₁ is much smaller than the true gradient
mean. The bias correction m / (1-β₁^t) scales up the estimate to compensate.
As t → ∞, β^t → 0, and 1/(1-β^t) → 1 (correction vanishes). Without bias correction,
Adam takes tiny steps in the first few iterations, hurting convergence early in training.

---

### Q2. When would you prefer SGD + Momentum over Adam?

**Answer:** SGD + Momentum is preferred in computer vision (ResNets, VGG) when training for
many epochs with a cosine schedule. With sufficient training time, SGD often generalizes
better than Adam — Adam's adaptive learning rates can lead to "sharp minima" that don't
generalize as well as the "flat minima" SGD tends to find. The trade-off: SGD requires
more careful hyperparameter tuning and more epochs. For quick experiments or NLP tasks,
Adam is almost always preferred.

---

### Q3. Your learning rate is 0.01 and training is stable. Why might you want to add a warmup schedule?

**Answer:** At initialization, weights are random and gradients can be large and inconsistent.
Taking large steps in this chaotic early landscape can send weights to bad regions that are
hard to recover from. Warmup gradually increases lr from near-zero, letting the model settle
into a stable region before taking full steps. This is especially important for transformers
where the architecture produces large gradient variance early on. Without warmup, transformer
training often diverges.

---

### Q4. The loss on two different runs with the same hyperparameters differs significantly. What's happening?

**Answer:** Non-determinism: random weight initialization, data shuffling, dropout, and even
floating-point non-determinism in GPU operations (CUDA) introduce randomness. Fix for
reproducibility: `torch.manual_seed(42)`, `np.random.seed(42)`, `torch.backends.cudnn.deterministic=True`.
But some variation is expected and acceptable — always run multiple seeds and report mean ± std.
Large variation suggests high variance in the optimization landscape (e.g., learning rate too
large, model too complex for dataset size).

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
