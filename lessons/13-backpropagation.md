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
