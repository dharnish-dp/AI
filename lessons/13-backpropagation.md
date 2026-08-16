# Lesson 13 — Backpropagation: How Networks Actually Learn

## Goal
Understand backpropagation at the algorithm level. This is the most important
algorithm in modern AI. Every model from a 2-layer network to GPT-4 trains via backprop.

## Prerequisites
Lesson 12 — Neural Networks from Scratch, Lesson 03 — Calculus

## After This Lesson You Will Be Able To
- Trace a gradient through any computational graph by hand
- Explain why backprop is efficient (linear time in network depth)
- Debug gradient issues: vanishing, exploding, dead neurons
- Understand PyTorch autograd at the conceptual level

---

## The Problem Backprop Solves

We need ∂L/∂w for every weight w in the network.
A network might have millions of weights.

**Naive approach:** compute ∂L/∂w numerically by perturbing each weight:
```
∂L/∂wᵢ ≈ (L(wᵢ + ε) - L(wᵢ)) / ε    for each weight i
```
For 1 million weights: 1 million forward passes per gradient update.
Completely impractical.

**Backpropagation:** compute ALL gradients in 2 forward/backward passes.
O(n) time for n parameters. This is why training is feasible.

---

## The Computational Graph

Every forward pass builds a computational graph:

```python
# Forward pass for a 2-layer network:
Z1 = X  @ W1 + b1    # matrix multiply, add bias
A1 = relu(Z1)         # activation
Z2 = A1 @ W2 + b2    # output layer
A2 = sigmoid(Z2)      # output activation
L  = cross_entropy(A2, y)   # loss

COMPUTATIONAL GRAPH:
X, W1, b1 → Z1 → A1 → Z2 ← W2, b2
                    ↓
                    A2 → L
                    ↑
                    y
```

Each arrow = an operation with a known derivative.
Backprop traverses this graph backward, applying chain rule at each step.

---

## Chain Rule Applied to the Graph

```
We want: ∂L/∂W1 (how much does loss change when W1 changes?)

Via chain rule:
∂L/∂W1 = ∂L/∂Z2 × ∂Z2/∂A1 × ∂A1/∂Z1 × ∂Z1/∂W1

Each term:
  ∂L/∂Z2  = A2 - y           (gradient of BCE loss through sigmoid)
  ∂Z2/∂A1 = W2.T             (gradient through matrix multiply)
  ∂A1/∂Z1 = relu_grad(Z1)    (gradient through ReLU: 0 or 1)
  ∂Z1/∂W1 = X.T              (gradient through matrix multiply)
```

Putting it together:
```python
# Layer 2 gradient
dZ2 = (A2 - y) / n                   # ∂L/∂Z2
dW2 = A1.T @ dZ2                     # ∂L/∂W2
db2 = np.sum(dZ2, axis=0)

# Propagate gradient backward through W2
dA1 = dZ2 @ W2.T                     # ∂L/∂A1

# Gradient through ReLU
dZ1 = dA1 * (Z1 > 0).astype(float)  # ∂L/∂Z1 (chain rule through activation)

# Layer 1 gradient
dW1 = X.T @ dZ1                      # ∂L/∂W1
db1 = np.sum(dZ1, axis=0)
```

This is backward propagation of gradients through the graph.

---

## Step-by-Step for a Single Neuron

Let's trace through the simplest possible case: one neuron, one sample.

```
Forward:
  z = w₁×2.0 + w₂×3.0 + b
    = 0.5×2.0 + 0.3×3.0 + 0.1
    = 1.0 + 0.9 + 0.1 = 2.0

  a = sigmoid(2.0) = 1/(1+e^-2) = 0.880

  L = -(y×log(a) + (1-y)×log(1-a))
    = -(1×log(0.880) + 0×log(0.120))   (y=1)
    = 0.128

Backward (chain rule):
  ∂L/∂a = -y/a + (1-y)/(1-a) = -1/0.880 = -1.136

  ∂a/∂z = a(1-a) = 0.880 × 0.120 = 0.106    (sigmoid gradient)

  ∂L/∂z = ∂L/∂a × ∂a/∂z = -1.136 × 0.106 = -0.120
         [Shortcut: for BCE + sigmoid, ∂L/∂z = a - y = 0.880 - 1 = -0.120 ✓]

  ∂z/∂w₁ = x₁ = 2.0
  ∂z/∂w₂ = x₂ = 3.0
  ∂z/∂b  = 1

  ∂L/∂w₁ = ∂L/∂z × ∂z/∂w₁ = -0.120 × 2.0 = -0.240
  ∂L/∂w₂ = ∂L/∂z × ∂z/∂w₂ = -0.120 × 3.0 = -0.360
  ∂L/∂b  = ∂L/∂z × ∂z/∂b  = -0.120 × 1.0 = -0.120

Gradient descent update (lr=0.1):
  w₁ ← 0.5 - 0.1×(-0.240) = 0.524   (increased, since ∂L/∂w₁ < 0)
  w₂ ← 0.3 - 0.1×(-0.360) = 0.336
  b  ← 0.1 - 0.1×(-0.120) = 0.112
```

---

## Harder Case: Vanishing Gradient Through 3 Sigmoid Layers, By Hand

The single-neuron example above had one layer, so nothing could vanish. Now chain
THREE sigmoid layers together — one scalar path — and watch the gradient shrink at
each step, with exact numbers, to see the 0.25^depth mechanism concretely instead
of just as an asymptotic claim.

```
Setup: a 1-1-1-1 network (one scalar unit per layer), all sigmoid activations.
  w1=0.8, w2=0.8, w3=0.8 (all biases = 0, for simplicity), input x=1.0, target y=1

FORWARD
  z1 = w1×x        = 0.8×1.0 = 0.8
  a1 = σ(0.8)      = 1/(1+e^-0.8) = 1/(1+0.4493) = 0.6900

  z2 = w2×a1       = 0.8×0.6900 = 0.5520
  a2 = σ(0.5520)   = 1/(1+e^-0.552) = 1/(1+0.5758) = 0.6347

  z3 = w3×a2       = 0.8×0.6347 = 0.5078
  a3 = σ(0.5078)   = 1/(1+e^-0.5078) = 1/(1+0.6018) = 0.6243

  L = -log(a3) = -log(0.6243) = 0.4710      (BCE with y=1)

BACKWARD — trace ∂L/∂w1, the EARLIEST weight, through all three sigmoid layers
  ∂L/∂a3 = -1/a3 = -1/0.6243 = -1.6018
  ∂a3/∂z3 = a3(1-a3) = 0.6243×0.3757 = 0.2346          ← sigmoid gradient, layer 3
  ∂L/∂z3 = -1.6018 × 0.2346 = -0.3758   [shortcut check: a3-y = 0.6243-1 = -0.3757 ✓]

  ∂z3/∂a2 = w3 = 0.8
  ∂L/∂a2 = -0.3758 × 0.8 = -0.3006

  ∂a2/∂z2 = a2(1-a2) = 0.6347×0.3653 = 0.2319          ← sigmoid gradient, layer 2
  ∂L/∂z2 = -0.3006 × 0.2319 = -0.0697

  ∂z2/∂a1 = w2 = 0.8
  ∂L/∂a1 = -0.0697 × 0.8 = -0.0558

  ∂a1/∂z1 = a1(1-a1) = 0.6900×0.3100 = 0.2139          ← sigmoid gradient, layer 1
  ∂L/∂z1 = -0.0558 × 0.2139 = -0.01193

  ∂z1/∂w1 = x = 1.0
  ∂L/∂w1 = -0.01193 × 1.0 = -0.01193

COMPARE to ∂L/∂w3 (the LAST weight, closest to the loss):
  ∂L/∂w3 = ∂L/∂z3 × ∂z3/∂w3 = -0.3758 × a2 = -0.3758 × 0.6347 = -0.2385
```

`∂L/∂w3 = -0.2385` versus `∂L/∂w1 = -0.01193` — the earliest weight's gradient is
about **20x smaller** than the last weight's, after only 3 layers, purely from
multiplying three sigmoid-gradient factors (0.2346 × 0.2319 × 0.2139 ≈ 0.01164,
close to the "each factor ≤ 0.25" bound of `0.25³=0.0156`) into the chain. With a
learning rate of 0.1, `w3` moves by `0.1×0.2385=0.0239` per step while `w1` moves by
only `0.1×0.01193=0.00119` per step — **w1 learns 20x slower than w3 on every single
update**, which is the vanishing gradient problem stated as a concrete, checkable
ratio rather than an abstract claim. Extending this same arithmetic to 10 layers
(0.25^10 ≈ 1e-6, and real sigmoid gradients at typical operating points are usually
well below the 0.25 maximum) is exactly why 10+ layer sigmoid networks were
considered essentially untrainable before ReLU and batch norm became standard.

---

## Local Gradients — The Key Abstraction

Each operation node has a simple local gradient. Backprop multiplies them together.

```
OPERATION     FORWARD           LOCAL GRADIENT
──────────────────────────────────────────────
Add           z = a + b         ∂z/∂a = 1,  ∂z/∂b = 1
Multiply      z = a × b         ∂z/∂a = b,  ∂z/∂b = a
ReLU          z = max(0, a)     ∂z/∂a = 1 if a>0, else 0
Sigmoid       z = σ(a)          ∂z/∂a = z(1-z)
Tanh          z = tanh(a)       ∂z/∂a = 1 - z²
MatMul        Z = A @ B         ∂L/∂A = (∂L/∂Z) @ B.T
                                ∂L/∂B = A.T @ (∂L/∂Z)
Sum           z = Σaᵢ           ∂z/∂aᵢ = 1 (for all i)
```

Backprop is just multiplying these local gradients together along the path from
loss to each weight.

### Deriving the MatMul Gradient Rule From Index Notation

The table states `∂L/∂A = (∂L/∂Z) @ B.T` for `Z = A @ B` without proof. Derive it
by writing the matmul out in scalar index notation and applying the chain rule term by term.

```
Z = A @ B  means, element by element:  Z_{ik} = Σⱼ A_{ij} B_{jk}
  (A is shape (m,n), B is shape (n,p), Z is shape (m,p))

We know dL/dZ (call it G, same shape as Z: (m,p)). We want dL/dA (shape (m,n)).

By the multivariate chain rule, summing over every place A_{ij} appears in Z:
  ∂L/∂A_{ij} = Σ_k (∂L/∂Z_{ik}) × (∂Z_{ik}/∂A_{ij})

Now compute the local term ∂Z_{ik}/∂A_{ij}. Since Z_{ik} = Σₗ A_{iℓ}B_{ℓk}:
  ∂Z_{ik}/∂A_{ij} = B_{jk}          (only the ℓ=j term survives; all others are constants w.r.t. A_{ij})

Substitute back:
  ∂L/∂A_{ij} = Σ_k G_{ik} × B_{jk} = Σ_k G_{ik} (B.T)_{kj}

This is EXACTLY the definition of matrix multiplication (G @ B.T)_{ij}:
  ∂L/∂A_{ij} = (G @ B.T)_{ij}   for every i,j
  ⟹  ∂L/∂A = G @ B.T = (∂L/∂Z) @ B.T                    ∎  (matches the table)
```

The `∂L/∂B = A.T @ (∂L/∂Z)` rule follows by the identical argument, differentiating
w.r.t. `B_{jk}` instead of `A_{ij}`:

```
∂Z_{ik}/∂B_{jk'} = A_{ij} if k=k' else 0
∂L/∂B_{jk} = Σᵢ G_{ik} × A_{ij} = Σᵢ (A.T)_{ji} G_{ik} = (A.T @ G)_{jk}
⟹  ∂L/∂B = A.T @ (∂L/∂Z)                                 ∎
```

This is worth internalizing because every deep learning framework's matmul backward
function is a direct, unmodified implementation of these two lines — there is no
additional cleverness hidden inside `torch.matmul`'s `.backward()`.

---

## PyTorch's Autograd — How It Works

PyTorch dynamically builds the computational graph as you run forward operations.
Each tensor operation creates a node in the graph with its backward function.

```python
import torch

x = torch.tensor([[2.0, 3.0]])
W = torch.randn(2, 4, requires_grad=True)   # track gradients
b = torch.zeros(4, requires_grad=True)

z = x @ W + b         # PyTorch records: "z came from matmul + add with W, b, x"
a = torch.relu(z)     # PyTorch records: "a came from relu of z"
loss = a.mean()       # PyTorch records: "loss came from mean of a"

# Now backprop:
loss.backward()       # traverses graph backward, accumulates ∂loss/∂W and ∂loss/∂b

print(W.grad)         # ∂loss/∂W — automatically computed!
print(b.grad)         # ∂loss/∂b — automatically computed!
```

### torch.no_grad() — During Inference

```python
# During inference, you don't need gradients
# Disabling autograd speeds things up and saves memory

model.eval()
with torch.no_grad():
    predictions = model(X_test)   # no graph is built, no gradients tracked
    # 2-3x faster, half the memory
```

---

## Gradient Problems and Solutions

### Vanishing Gradients

```
Chain rule in deep network:
  ∂L/∂W₁ = (∂L/∂A₅) × (∂A₅/∂Z₅) × (∂Z₅/∂A₄) × ... × (∂Z₁/∂W₁)

For sigmoid: each ∂A/∂Z ≤ 0.25
For 10 layers: 0.25^10 ≈ 0.000001

The gradient at layer 1 ≈ 0. It never updates.

SOLUTIONS:
1. Use ReLU instead of sigmoid in hidden layers
2. Batch Normalization (normalizes activations each layer)
3. Residual connections (ResNet) — gradient highway around layers
4. Careful initialization (He initialization)
```

### Exploding Gradients

```
If weight matrices have large singular values:
  gradient grows exponentially through layers → NaN loss

SOLUTIONS:
1. Gradient clipping: cap gradient magnitude at threshold
   torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

2. Careful initialization
3. Batch Normalization
```

### Dead ReLU Neurons

```
If a neuron's pre-activation z is always negative:
  ReLU(z) = 0 always
  gradient = 0 always
  weight never updates
  "Dead neuron" — permanently inactive

SOLUTIONS:
1. Lower learning rate (large updates push neurons negative)
2. Leaky ReLU: f(z) = z if z>0, else 0.01z (small gradient for negatives)
3. ELU, SELU (other activation variants)
```

```python
# Leaky ReLU in PyTorch
nn.LeakyReLU(negative_slope=0.01)
```

---

## Gradient Checking — Verifying Your Implementation

Numerically verify your analytical gradients:

```python
def gradient_check(model, X, y, epsilon=1e-5):
    """Check analytical gradients against numerical gradients."""
    # Get analytical gradients from backprop
    y_pred, cache = model.forward(X)
    grads_W_analytical, _ = model.backward(y, cache)

    # Check each weight
    for layer_idx in range(len(model.weights)):
        W = model.weights[layer_idx]
        for i in range(W.shape[0]):
            for j in range(W.shape[1]):
                # Numerical gradient
                W[i,j] += epsilon
                loss_plus, _ = model.forward(X)
                loss_plus = model.compute_loss(loss_plus, y)

                W[i,j] -= 2*epsilon
                loss_minus, _ = model.forward(X)
                loss_minus = model.compute_loss(loss_minus, y)

                W[i,j] += epsilon  # restore

                numerical = (loss_plus - loss_minus) / (2*epsilon)
                analytical = grads_W_analytical[layer_idx][i,j]

                rel_error = abs(numerical - analytical) / (abs(numerical) + abs(analytical) + 1e-8)
                if rel_error > 1e-5:
                    print(f"GRADIENT ERROR at layer {layer_idx}[{i},{j}]: "
                          f"numerical={numerical:.6f}, analytical={analytical:.6f}, "
                          f"relative_error={rel_error:.2e}")

# Good implementation: relative errors < 1e-6
# Buggy implementation: relative errors > 1e-4 → there's a bug in backprop
```

---

## Summary

- Backprop = chain rule applied to the computational graph, backward from loss
- Each operation has a known local gradient; backprop multiplies them along paths
- Efficient: compute all gradients in O(n) time via one backward pass
- PyTorch autograd builds the graph dynamically; `loss.backward()` traverses it
- Vanishing gradients → use ReLU, batch norm, residual connections
- Exploding gradients → use gradient clipping
- Dead ReLU → use leaky ReLU or lower learning rate

---

## Check Your Understanding — Q&A

### Q1. Why is backpropagation so much faster than computing numerical gradients?

**Answer:** Numerical gradient requires 2 forward passes per parameter (one for +ε, one for -ε).
For 1 million parameters that's 2 million forward passes per update step. Backpropagation
computes ALL gradients in one forward pass + one backward pass (same computational cost as
2 forward passes total, regardless of number of parameters). Backprop is O(n) in parameters;
numerical differentiation is O(n) forward passes each costing O(n) = O(n²) total.

---

### Q2. Why is the gradient of BCE + sigmoid given by (a - y) — such a simple form?

**Answer:** The derivative of BCE loss w.r.t. the pre-sigmoid output z involves the chain rule
through both the loss function and the sigmoid. The BCE gradient ∂L/∂a = -y/a + (1-y)/(1-a),
and the sigmoid gradient ∂a/∂z = a(1-a). Multiplying these:
(-y/a + (1-y)/(1-a)) × a(1-a) = -y(1-a) + (1-y)a = a - y.
The complexity cancels out. This is why BCE is the canonical loss for sigmoid outputs —
the combined gradient is maximally clean.

---

### Q3. Your training loss is NaN after 5 epochs. What do you check first?

**Answer:** (1) Learning rate — most common cause. Cut it by 10×. (2) Gradient clipping —
add `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)` before `optimizer.step()`.
(3) Input data — check for NaN/Inf values in X or y. (4) Loss function — verify no log(0)
(add epsilon to probabilities). (5) Weight initialization — very large initial weights cause
exploding activations and NaN gradients from the first iteration.

---

### Q4. What is the purpose of calling `optimizer.zero_grad()` before `loss.backward()`?

**Answer:** PyTorch accumulates (adds) gradients into `.grad` attributes by default, instead
of replacing them. If you call `backward()` twice without zeroing, the second call ADDS to
existing gradients from the first call. Over multiple training steps without zeroing, gradients
grow unboundedly. `zero_grad()` resets all `.grad` to zero so each step's gradient is computed
fresh. This design (accumulation) is intentional — useful for gradient accumulation across
micro-batches, but requires explicit zeroing for standard training.

---

## Failure Modes & Production War Stories

**1. A gradient-check utility reported relative error 3.2e-3 (borderline) that turned out to be a real bug, not floating-point noise.**
The team's `relu_grad` used `(z >= 0)` instead of `(z > 0)`, matching neither PyTorch's
convention nor causing catastrophic failure — training "worked," just slightly worse
than a reference implementation. The gradient check (comparing numerical vs analytical
gradients, threshold 1e-5 for "good") flagged 3.2e-3, which the team initially dismissed
as float32 imprecision. Diagnosis: switching the gradient check to float64 (numpy
`dtype=np.float64`) kept the SAME 3.2e-3 discrepancy — ruling out floating-point noise,
since true numerical noise shrinks by orders of magnitude when precision increases, but
a real algorithmic bug does not. Fix: corrected the boundary convention; relative error
dropped to 4e-9 (real float64 noise level) after the fix.

**2. Training was 6x slower than expected because `torch.no_grad()` was missing during validation, silently building a full computational graph every eval step.**
Root cause: the validation loop called `model(X_val)` without wrapping it in
`torch.no_grad()` (or `model.eval()` + no_grad together), so PyTorch tracked every
operation for a graph it would never call `.backward()` on. For a model with 50M
parameters evaluated on a 20% validation split every epoch, this doubled memory
pressure (activations retained for a backward pass that never happened) and added
measurable overhead building/tearing down graph nodes. Diagnosis: profiling showed
validation steps taking nearly as long as training steps despite doing no backward
pass — a red flag, since forward-only should be roughly 1/3 the cost of forward+backward
(per the FLOP accounting in Lesson 12's drills). Fix: added `with torch.no_grad():`
around the entire validation loop; validation epoch time dropped from 45s to 12s.

**3. Exploding gradients caused loss to become NaN at exactly epoch 47, always — a suspiciously precise, reproducible failure.**
The reproducibility (same epoch every run, same seed) ruled out random noise as the
cause and pointed to a deterministic interaction between the learning rate schedule
and a specific weight configuration. Root cause: a cosine-annealing schedule
INCREASED the effective learning rate briefly during a restart cycle at epoch 47,
right as weight norms in one layer had grown large from earlier unclipped updates —
the combination pushed a matmul's output past float32's range (~3.4e38), producing
inf, and `inf × 0` or `inf - inf` in the next operation produced NaN. Diagnosis:
logging `torch.isnan(loss)` alongside per-layer weight norms showed one layer's
weight norm growing monotonically from epoch 1 to 47, crossing a threshold right
before the NaN. Fix: added `clip_grad_norm_(model.parameters(), max_norm=1.0)` before
every `optimizer.step()`; the same run trained past epoch 47 with no NaN, confirming
the diagnosis.

**4. A custom loss function's backward pass was correct in isolation but produced wrong gradients when composed with a downstream layer — a chain-rule composition bug, not a local bug.**
The custom loss's local gradient `∂L/∂ŷ` was independently unit-tested and correct.
But the model still trained incorrectly. Root cause: the custom loss was applied to
`log_softmax` outputs under the (undocumented) assumption that inputs were raw logits,
so the actual composed gradient through `∂L/∂ŷ × ∂ŷ/∂z` double-counted a log operation
that had already been applied upstream — each piece was locally correct, but the two
pieces together implemented the wrong composite function. Diagnosis: full end-to-end
gradient check (input to loss, not just the loss function alone) caught a ~40%
relative error, while a check of the loss function's local gradient in isolation
showed near-zero error — proving the bug lived in the INTERFACE between two correct
components, not in either component itself. Fix: standardized on raw logits as the
loss function's input contract everywhere in the codebase, removing the redundant log.

**5. Mixed-precision (fp16) training produced silently wrong gradients for small-magnitude weights, invisible until a downstream metric regressed 2 weeks later.**
fp16 has a much smaller representable range and precision than fp32. Gradients on
the order of 1e-6 to 1e-8 (common in later stages of training as the loss surface
flattens) underflowed to exactly 0.0 in fp16, silently halting updates for the
affected weights — no error, no NaN, just quietly frozen parameters. Diagnosis:
comparing final weight values between an fp16 run and an fp32 run on the same seed
showed a subset of weights identical to their INITIALIZATION values in the fp16 run
— i.e., those weights never moved at all. Fix: switched to automatic mixed precision
with gradient scaling (`torch.cuda.amp.GradScaler`), which multiplies the loss by a
large scale factor before `.backward()` specifically to lift small gradients out of
fp16's underflow range, then unscales before the optimizer step.

---

## Interview-Level Drills

### D1. Derive, from the chain rule, why the combined gradient of binary cross-entropy loss through a sigmoid is exactly `(a - y)`, showing every algebraic step (not just citing the result).

**Answer:**
```
L = -[y log(a) + (1-y) log(1-a)],  a = σ(z)

∂L/∂a = -[y/a - (1-y)/(1-a)] = -y/a + (1-y)/(1-a)

∂a/∂z = a(1-a)     (standard sigmoid derivative, itself derivable from
                     d/dz [1/(1+e^-z)] = e^-z/(1+e^-z)² = a(1-a))

∂L/∂z = ∂L/∂a × ∂a/∂z
      = [-y/a + (1-y)/(1-a)] × a(1-a)
      = -y/a × a(1-a) + (1-y)/(1-a) × a(1-a)
      = -y(1-a) + (1-y)a
      = -y + ya + a - ya
      = a - y                                    ∎
```
The `ya` terms cancel exactly, leaving the remarkably simple `a - y`. This cancellation
is why BCE is specifically paired with sigmoid (and categorical cross-entropy with
softmax, by an analogous derivation) — the gradient signal is clean and well-scaled by
construction, not an accident of convenient notation.

### D2. Why is backprop O(n) in the number of parameters while numerical differentiation is O(n²)? Be precise about what "n" refers to in each factor.

**Answer:** Numerical differentiation needs one forward pass PER PARAMETER (perturb
w_i, run forward, measure ΔL) — that's n forward passes, and each forward pass itself
costs O(n) work (roughly proportional to the number of parameters/connections it
touches, from the matmul FLOP counts). So total cost is `n forward passes × O(n) per
pass = O(n²)`. Backprop computes the gradient for ALL n parameters using exactly one
forward pass (O(n)) plus one backward pass (O(n), per Lesson 12's ~2x-forward
derivation) — total O(n), independent of how many separate parameters you need
gradients for, because the chain rule reuses the same intermediate `∂L/∂Z` values for
every weight matrix feeding into that Z. The "n²  vs n" comparison is really "n forward
passes of cost n" vs "1 backward pass of cost n" — backprop's advantage comes from
sharing computation across parameters, not from a fundamentally cheaper single operation.

### D3. Your gradient check passes with relative error 1e-7 in float64 but fails with relative error 5e-3 in float32, using the identical model and identical epsilon. What does this tell you, and what would you change?

**Answer:** This is expected, not a bug — it's a statement about floating-point
precision, not about correctness of the analytical gradient. Float32 has ~7 decimal
digits of precision; the finite-difference numerical gradient `(L(w+ε)-L(w-ε))/(2ε)`
involves subtracting two nearly-equal numbers (catastrophic cancellation), amplifying
float32's relative rounding error by roughly `1/ε` in the worst case. With a typical
`ε=1e-5` and float32 epsilon ~1e-7, the numerical gradient itself carries error on the
order of `1e-7/1e-5 = 1e-2` relative — consistent with the observed 5e-3. The fix isn't
to distrust the analytical gradient; it's to always run gradient checks in float64 (as
in war story #1 above), and/or increase ε slightly to balance truncation error (which
grows with ε) against cancellation error (which shrinks with ε) — the optimal ε for
float64 finite differences is typically around 1e-5 to 1e-7; for float32 you'd need a
different, usually larger, ε or you'll always see this artifact regardless of whether
the code is correct.

### D4. In a computational graph where one intermediate value `A` is used as input to THREE different downstream operations, how does backprop combine the gradients flowing back from each, and why is that mathematically required (not just a convenient engineering choice)?

**Answer:** If A feeds into three branches producing L1(A), L2(A), L3(A) that are then
summed (or otherwise combined) into the final loss `L = f(L1,L2,L3)`, the multivariate
chain rule requires `∂L/∂A = Σᵢ (∂L/∂Lᵢ)(∂Lᵢ/∂A)` — you SUM the gradient contributions
from every path that A influences. This is a direct consequence of the total derivative
of a multivariable function; it is not an implementation convenience, it is the only
mathematically correct way to compute ∂L/∂A when A has multiple "downstream consumers."
This is exactly why PyTorch's `.grad` attribute ACCUMULATES (adds) across multiple
`.backward()` calls on the same graph, and why forgetting `zero_grad()` produces
silently-wrong (over-large) gradients rather than an error — the accumulation behavior
is the correct behavior for the multi-consumer case; it's only wrong when you don't want
contributions from a previous, unrelated batch to add in.

### D5. What would you check first if a from-scratch backprop implementation trains successfully on a batch size of 1 but diverges (NaN loss) as soon as you switch to batch size 32?

**Answer:** First check whether any gradient computation incorrectly assumes a
per-sample shape instead of a batched shape — the most common bug is forgetting to sum
(not average) `db = np.sum(dZ, axis=0)` over the batch dimension, or dividing by the
wrong `n` (e.g., dividing by 1 instead of 32, or vice versa) in the loss/gradient
normalization, which would scale gradients by up to 32x and could push weights into an
unstable/exploding regime that a batch-of-1 run (where the bug's scale factor is 1)
would never expose. Second, check whether an operation is elementwise where it should
be batch-aware (or vice versa) — e.g., `np.clip` bounds applied per-batch statistics
instead of per-sample. Third, verify the loss function's averaging (`/n`) matches the
gradient's averaging exactly (Lesson 13's `dZ2 = (A2-y)/n` pattern) — a mismatch between
"loss averaged over batch, but gradient not averaged" is a specific, very common bug
that manifests exactly as "works at batch=1, explodes at larger batch."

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
