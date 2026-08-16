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

### Harder Case: Plain SGD Oscillates on an Ill-Conditioned Bowl — Momentum Damps It, By the Numbers

Use the textbook example of a bad loss surface: `L(w1,w2) = 0.5×w1² + 12.5×w2²` — a
bowl that's steep in the w2 direction (coefficient 12.5) and shallow in the w1
direction (coefficient 0.5), a curvature ratio of 25:1. The gradient is
`∂L/∂w1 = w1`, `∂L/∂w2 = 25×w2`. Start at `(w1,w2) = (1.0, 1.0)`, `lr = 0.05`.

```
PLAIN SGD, no momentum:  w ← w - lr×∇L

Step 1: g = (1.0, 25.0)
  w1 = 1.0 - 0.05×1.0  = 0.9500
  w2 = 1.0 - 0.05×25.0 = 1.0 - 1.25 = -0.2500     ← overshot PAST zero already

Step 2: g = (0.9500, 25×(-0.25)) = (0.9500, -6.2500)
  w1 = 0.9500 - 0.05×0.9500  = 0.9025
  w2 = -0.2500 - 0.05×(-6.25) = -0.2500 + 0.3125 = 0.0625    ← overshot back

Step 3: g = (0.9025, 25×0.0625) = (0.9025, 1.5625)
  w1 = 0.9025 - 0.05×0.9025 = 0.8574
  w2 = 0.0625 - 0.05×1.5625 = 0.0625 - 0.0781 = -0.0156      ← still bouncing sign

w2 trajectory: 1.0 → -0.25 → 0.0625 → -0.0156 → ...   (sign flips EVERY step,
magnitude shrinking by exactly 0.25x each time since |1 - lr×25| = |1-1.25| = 0.25)
Meanwhile w1 trajectory: 1.0 → 0.95 → 0.9025 → 0.8574 → ...  (smooth, monotonic,
shrinking by (1-lr×1) = 0.95x per step — barely making progress)

At this lr, w2 (the steep direction) oscillates in sign every step while w1 (the
shallow direction) creeps down 20x more slowly per unit of "danger" — this IS the
"ravine" problem from the top of this lesson, shown as literal numbers, not a diagram.
```

```
MOMENTUM (β=0.9), same start, same lr=0.05:   v ← β·v + (1-β)·g,  w ← w - lr·v

Step 1: g=(1.0,25.0), v_0=(0,0)
  v1 = 0.9×0 + 0.1×(1.0,25.0) = (0.10, 2.50)
  w1 = 1.0000 - 0.05×0.10 = 0.9950
  w2 = 1.0000 - 0.05×2.50 = 0.8750

Step 2: g=(0.9950, 25×0.8750)=(0.9950, 21.875)
  v2 = 0.9×(0.10,2.50) + 0.1×(0.9950,21.875) = (0.090+0.0995, 2.25+2.1875) = (0.1895, 4.4375)
  w1 = 0.9950 - 0.05×0.1895 = 0.9855
  w2 = 0.8750 - 0.05×4.4375 = 0.8750 - 0.2219 = 0.6531

Step 3: g=(0.9855, 25×0.6531)=(0.9855, 16.328)
  v3 = 0.9×(0.1895,4.4375) + 0.1×(0.9855,16.328) = (0.1706+0.0986, 3.994+1.633) = (0.2692, 5.627)
  w1 = 0.9855 - 0.05×0.2692 = 0.9721
  w2 = 0.6531 - 0.05×5.627  = 0.6531 - 0.2814 = 0.3718

w2 trajectory: 1.0 → 0.875 → 0.653 → 0.372 → ...    NO SIGN FLIPS — monotonically
decreasing toward 0, because the exponential moving average of the gradient smooths
out the overshoot that plain SGD's single noisy gradient sample caused every step.
```

**The mechanism, stated precisely:** plain SGD's step in the w2 direction is
`lr × 25 × w2 = 1.25 × w2`, and since `1.25 > 1`, each step OVERSHOOTS the minimum by
a factor of 0.25 in the opposite direction — this is a discrete-time instability
condition (`|1 - lr×curvature| > 1`), not a vague "bounciness." Momentum's velocity
term is a weighted average of the last several raw gradients, which damps this
overshoot because consecutive raw gradients in a flip-flopping direction partially
cancel in the average, while consecutive gradients in a consistent direction (like w1)
reinforce each other — exactly the "builds up in consistent directions, cancels in
oscillating directions" intuition, now demonstrated as exact numbers rather than metaphor.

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

### Deriving the Bias-Correction Term From First Principles

The Q&A section asserts that `m/(1-β₁ᵗ)` corrects for the zero initialization —
here is the actual derivation, unrolling the recursion to see exactly where the
`1-β^t` factor comes from.

```
Definition:  m_t = β·m_{t-1} + (1-β)·g_t,   with m_0 = 0

Unroll the recursion:
  m_1 = β·m_0 + (1-β)g_1 = (1-β)g_1
  m_2 = β·m_1 + (1-β)g_2 = β(1-β)g_1 + (1-β)g_2
  m_3 = β·m_2 + (1-β)g_3 = β²(1-β)g_1 + β(1-β)g_2 + (1-β)g_3

By induction, the general pattern is:
  m_t = (1-β) Σ_{i=1}^{t} β^{t-i} g_i

Now take the expectation, ASSUMING the true gradient is roughly stationary
(E[g_i] ≈ g for all i, a reasonable local approximation):
  E[m_t] = (1-β) Σ_{i=1}^t β^{t-i} · g = g·(1-β)·Σ_{i=1}^t β^{t-i}

The sum Σ_{i=1}^t β^{t-i} is a finite geometric series with t terms, ratio β:
  Σ_{i=1}^t β^{t-i} = β^{t-1} + β^{t-2} + ... + β^0 = (1-β^t)/(1-β)

Substitute back:
  E[m_t] = g·(1-β)·(1-β^t)/(1-β) = g·(1-β^t)

So:  E[m_t] = g × (1-β^t)     — the raw moving average is biased LOW by exactly
                                the factor (1-β^t), not by some vague "early
                                steps are off" hand-wave.

To recover an UNBIASED estimate, divide by that exact factor:
  m̂_t = m_t / (1-β^t)   ⟹   E[m̂_t] = g·(1-β^t)/(1-β^t) = g          ✓ unbiased
```

**Numerical check at t=1, β=0.9:** `1-β^1 = 0.1`. If the true gradient is g=0.6
(constant), `m_1 = (1-0.9)×0.6 = 0.06` — the raw estimate reports 0.06 when the truth
is 0.6, a 10x underestimate, exactly matching `1/(1-β^1) = 1/0.1 = 10`. This is why the
worked Adam example earlier divides `m=0.0600` by `0.1` to get `m̂=0.600` — that's not
an approximation, it's the exact correction this derivation predicts. At t=10,
`1-0.9^10 = 1-0.3487 = 0.6513`, so the correction factor shrinks to `1/0.6513≈1.535` —
still meaningfully correcting, but far less than the 10x correction at t=1. By t=100,
`0.9^100 ≈ 2.66e-5`, so the correction factor is `≈1.0000266` — effectively gone, exactly
as the asymptotic claim `β^t→0` predicted.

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

## Failure Modes & Production War Stories

**1. Switching from Adam (lr=1e-3) to plain SGD with the SAME learning rate caused immediate divergence to NaN within 5 steps.**
A team copied a config from an Adam-tuned model to an SGD-based one, keeping
`lr=1e-3`, assuming "the lr is the lr." Root cause: Adam's effective per-parameter
step size is `lr × m̂/(√v̂+ε)`, which is roughly `lr × sign(gradient)` in magnitude once
warmed up (since `m̂/√v̂` is normalized to O(1) by construction) — so Adam at lr=1e-3
takes steps of size ~1e-3 regardless of raw gradient magnitude. Plain SGD takes steps
of size `lr × |gradient|` directly — if raw gradients were O(10) (common in
un-normalized early layers), SGD's actual step was `1e-3 × 10 = 1e-2`, 10x larger than
intended, compounding across layers until weights blew up. Diagnosis: printing raw
gradient norms (not just loss) showed values in the 5-50 range, far larger than Adam's
normalized ~1 scale had been hiding. Fix: SGD typically needs lr an order of magnitude
or two LARGER than Adam for the same problem (e.g., SGD lr=0.01-0.1 vs Adam lr=1e-3-3e-4)
— the two are not interchangeable at the same numeric lr value.

**2. A OneCycleLR schedule with `max_lr` copied from a different model architecture caused loss to spike by 400% exactly at the peak of the cycle, then recover.**
Root cause: `max_lr` is architecture- and batch-size-dependent (it's roughly the
largest lr the specific loss landscape can tolerate without diverging), and the team
reused a `max_lr=0.01` tuned for a smaller model on a 3x-larger model with the same
batch size. At the schedule's peak (around 30-40% through training for the default
warmup fraction), the lr briefly exceeded the new model's stability threshold, causing
a transient loss spike from 0.8 to ~4.0 before the cosine-decay half of the cycle
brought lr back down and the model recovered. Diagnosis: the spike's TIMING (aligned
exactly with the scheduler's documented peak-lr point, not random) was the giveaway —
random instability wouldn't line up with a scheduler's known peak. Fix: ran the
learning-rate range test (gradually increasing lr over a few hundred steps, plotting
loss vs lr) on the new architecture specifically, and set `max_lr` to roughly 1/10th of
the lr where loss started visibly diverging in that test.

**3. Gradient clipping with `max_norm=1.0` silently masked a real exploding-gradient bug for 3 weeks, until a different bug surfaced the same underlying issue.**
Gradient clipping is a safety net, not a fix — it caps the SYMPTOM (large gradient
norm) without addressing the CAUSE (in this case, a missing normalization layer after
a newly added skip connection that let activation magnitudes grow across residual
blocks). Because clipping kept the loss curve looking "fine," the underlying
instability went unnoticed. Diagnosis: only surfaced when the team disabled clipping
for an ablation study and watched the loss immediately go to NaN within 20 steps —
proving the model was on the edge of instability the entire time, just papered over.
Fix: added a normalization layer at the point the residual connection joined the main
path; after the fix, gradient norms stayed under 2.0 naturally, and clipping (still
kept as a safety net at max_norm=5.0) never actually triggered during normal training.

**4. Reducing batch size from 256 to 32 without adjusting the learning rate caused training to become 8x noisier and take 3x longer to reach the same validation loss.**
Root cause: gradient noise (variance of the mini-batch gradient estimate around the
true full-batch gradient) scales as `1/batch_size` — going from 256 to 32 is an 8x
reduction in batch size, which increases gradient variance by roughly 8x (the standard
error of the mean scales as `1/√n`, so variance scales as `1/n`). The SAME learning
rate that was appropriately sized for 256's lower-variance gradients was now too
aggressive relative to the noisier 32-batch gradients, causing more oscillation and
slower net progress despite more frequent updates. Diagnosis: plotting loss curves for
both batch sizes on the same x-axis (wall-clock time, not steps) showed the batch-32
run visibly noisier with larger local fluctuations. Fix: applied the square-root
scaling heuristic, reducing lr by `√8 ≈ 2.83x` when reducing batch size by 8x
(alternative heuristics use linear scaling in the opposite direction — going up in
batch size — but sqrt scaling is the more commonly validated rule when going down).

**5. AdamW's weight decay was silently 100x too strong after a naive migration from Adam + L2 regularization, causing severe underfitting.**
Adam (with L2 regularization added to the loss, the older/incorrect approach) and
AdamW (proper decoupled weight decay) use the `weight_decay` HYPERPARAMETER differently
— in the older Adam+L2 approach, the effective decay strength gets divided by
`(√v̂+ε)` along with the gradient (an unintended side effect of how L2 was bolted onto
Adam), while AdamW applies decay directly and independently of the adaptive
denominator. A team migrated a `weight_decay=0.01` value tuned for old-style Adam+L2
directly into `AdamW(weight_decay=0.01)`, not realizing the same numeric value now
applied roughly 100x more aggressively for parameters with small `√v̂` (common for
well-conditioned parameters late in training). Diagnosis: weight norms collapsed
toward zero over training (`model.parameters()` L2 norm plotted per epoch showed
monotonic shrinkage far beyond the L2-in-loss baseline), and training loss plateaued
far above the achievable minimum. Fix: re-tuned weight_decay from scratch for AdamW
(typically needs to be re-searched, not copied) — found 1e-4 was the right order of
magnitude for this model, not 1e-2.

---

## Interview-Level Drills

### D1. Derive the exact instability condition for plain gradient descent on a 1-D quadratic `L(w) = ½c·w²`, and connect it to the ravine example in this lesson.

**Answer:** The gradient is `∇L = c·w`, so the update is `w ← w - lr·c·w = (1-lr·c)·w`.
After t steps, `w_t = (1-lr·c)^t · w_0`. This converges to 0 (the minimum) if and only
if `|1-lr·c| < 1`, i.e. `0 < lr·c < 2`, i.e. `lr < 2/c`. If `lr·c > 1` (but still < 2),
the sequence OVERSHOOTS the minimum every step (sign flips) but still converges,
shrinking by a factor of `|1-lr·c|` each step — exactly the `0.25` shrinkage factor
observed for w2 in the ravine example (`lr·c = 0.05×25 = 1.25`, so
`|1-1.25|=0.25`). If `lr·c > 2`, `|1-lr·c|>1` and the sequence diverges — this is the
precise boundary between "oscillating but converging" (as in the worked example) and
"diverging to infinity." In a multi-dimensional ravine, each direction has its OWN
effective curvature c, so a single lr that's safe for the shallow direction
(`lr < 2/c_shallow`) can be dangerously close to or past the instability boundary for
the steep direction (`lr·c_steep` near or above 2) — this is precisely why a single
global learning rate struggles on ill-conditioned surfaces, motivating momentum and
per-parameter adaptive methods.

### D2. Why does Adam sometimes generalize worse than SGD+Momentum despite converging faster, and what evidence would you look for to confirm this is actually happening in your model?

**Answer:** One well-supported hypothesis is that Adam's per-parameter adaptive
scaling (`update ∝ g/√v̂`) effectively normalizes away curvature information that plain
SGD's uniform step size respects — Adam can take large steps in directions of small
but consistent gradient (small v̂), which can settle into "sharp" minima (high
curvature, narrow basins) that fit training data well but generalize less robustly
than the "flatter" minima SGD tends to find when curvature differences naturally slow
its progress in sharp directions. Evidence to look for: (1) a persistent train/val gap
that's larger for the Adam-trained model at equal training loss (not just equal
epochs); (2) plotting the trace or largest eigenvalue of the loss Hessian (or a cheap
proxy: sensitivity of loss to small random weight perturbations) at the found minimum —
a sharper minimum shows loss increasing faster under small perturbations; (3) directly
comparing final validation performance of Adam vs SGD+Momentum+cosine-schedule trained
for the SAME wall-clock/epoch budget, which is the empirical test that actually
matters, since the theoretical sharp/flat-minima story is suggestive but not the
complete picture.

### D3. What specifically breaks about gradient-based optimization at very large batch sizes (e.g., 32,000+), and what's the standard mitigation?

**Answer:** As batch size grows, the mini-batch gradient converges to the true
full-batch gradient (variance shrinks as `1/batch_size`), which sounds purely
beneficial — but it removes the beneficial NOISE that helps SGD escape sharp minima
and saddle points early in training, and empirically, very large batches need a
correspondingly larger learning rate to make comparable progress per epoch (since each
step is more "confident" but there are fewer steps per epoch) — yet naively scaling lr
linearly with batch size (the standard heuristic, lr ∝ batch_size) causes instability
in the first few iterations, when weights are randomly initialized and gradients are
least trustworthy. The standard mitigation is LR WARMUP: start with a small lr for the
first several hundred/thousand steps regardless of the eventual target lr, then ramp
up to the batch-size-scaled target — this is precisely why warmup schedules become
essential (not just nice-to-have) specifically in large-batch, large-model training
regimes (this is also why "Warmup + Cosine (The Transformer Standard)" earlier in this
lesson is universal for large-batch transformer pretraining specifically, not smaller
models trained with small batches).

### D4. Your loss decreases smoothly for 200 epochs, then suddenly spikes to 5x its previous value at epoch 201, and never fully recovers even though nothing in the schedule or data changed at that point. What's the first thing you check?

**Answer:** First check whether ANY scheduled event happens to land near epoch 201 —
even if you believe "nothing changed," check the learning rate value itself at that
exact epoch (schedulers can have off-by-one boundary issues, or a `CosineAnnealingLR`
restart if `T_max` was miscalculated to restart there) and check for any data-loader
epoch-boundary effect (e.g., a shuffle seed reset, or a specific "hard" batch of
outliers that happens to land in that position due to a fixed shuffle order). Second,
check weight/gradient norms in the epochs immediately preceding 201 — a spike that
"never fully recovers" (as opposed to a transient spike-and-recover, as in war story
#2) suggests weights crossed into a qualitatively different, harder-to-escape region
of the loss landscape (e.g., a very sharp local structure, or a numerical instability
that partially corrupted a normalization layer's running statistics if using batch
norm) — checking `bn.running_mean`/`running_var` for sudden jumps is a concrete,
specific check for that particular mechanism, since batch norm statistics update via
their own momentum term and can develop their own instability independent of the
optimizer's gradients.

### D5. Prove that RMSProp's update rule is scale-invariant to a constant rescaling of the loss function, while plain SGD is not, and explain why this property matters in practice.

**Answer:** Suppose the loss is rescaled: `L' = k·L` for constant `k>0`. Then the
gradient rescales identically: `g' = k·g`. Plain SGD's update is `w ← w - lr·g' =
w - lr·k·g` — the effective step size is scaled by `k`, so doubling the loss scale
doubles every SGD step, requiring you to re-tune `lr` by `1/k` to compensate. RMSProp's
update is `w ← w - lr·g'/√(s'+ε)` where `s' = β·s'_{prev} + (1-β)(g')² = k²·s`
(assuming steady state, s scales by k² since it's an average of squared gradients).
So the update becomes `lr·k·g/√(k²·s+ε) ≈ lr·k·g/(k·√s) = lr·g/√s` — the `k` cancels
(exactly, when ε is negligible relative to k²s), making RMSProp's step SIZE
INDEPENDENT of the loss scale `k`. This matters practically because it means RMSProp
(and Adam, which inherits this property) is far less sensitive to how you scale your
loss function (e.g., choosing sum vs mean over the batch, or choosing to weight
different loss terms by arbitrary constants in a multi-task setup) — plain SGD would
require re-tuning `lr` every time such a scale changes, while Adam/RMSProp
self-normalize away much of that sensitivity, which is one more reason they're the
more forgiving default for quick experimentation.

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
