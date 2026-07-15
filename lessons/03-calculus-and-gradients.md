# Lesson 03 — Calculus: Derivatives, Gradients, and the Chain Rule

## Goal
Understand derivatives and gradients well enough to understand how every ML model
learns. You only need one concept from calculus: the gradient is the direction of
steepest increase. Learning = follow the negative gradient.

## Prerequisites
Lesson 02 — Linear Algebra

## After This Lesson You Will Be Able To
- Explain what a derivative means in plain English
- Extend that to gradients in multiple dimensions
- Apply the chain rule to understand backpropagation (Lesson 13)
- Read ML papers that use ∂L/∂w notation without confusion

---

## Why Calculus?

Training a model means: find the parameters (weights) that minimize the loss.
The loss is a function of the weights. To minimize a function, you need to
know which direction to move — that's what derivatives tell you.

**Calculus for ML = one concept: the gradient points uphill, so go downhill.**

---

## The Derivative — One Concept That Explains Everything

### What Is a Derivative?

A derivative answers: *"If I change this input slightly, how much does the output change?"*

```
f(x) = x²

f(2)   = 4
f(2.001) = 4.004001

Change in output / Change in input = 0.004001 / 0.001 ≈ 4

The derivative of x² at x=2 is 4.
This means: at x=2, increasing x by 1 increases f(x) by ~4.
```

Formally: `f'(x) = lim[h→0] (f(x+h) - f(x)) / h`

But you don't need to compute limits. You need to understand the meaning.

### The Geometric Meaning

The derivative is the **slope of the tangent line** at a point.

```
f(x) = x²

      f(x)
       |        /
       |       / ← slope = 4 (derivative at x=2)
       |    * /
       |   /
       |  /
       | /
       |/
       +----------→ x
              x=2
```

- Positive derivative → function is increasing
- Negative derivative → function is decreasing
- Zero derivative → at a minimum or maximum (flat tangent)

---

## Common Derivatives (The Ones Used in ML)

```
f(x) = c        →  f'(x) = 0        (constant → zero)
f(x) = x        →  f'(x) = 1        (line → slope 1)
f(x) = x²       →  f'(x) = 2x       (parabola)
f(x) = x³       →  f'(x) = 3x²
f(x) = eˣ       →  f'(x) = eˣ       (e is special: derivative = itself)
f(x) = ln(x)    →  f'(x) = 1/x
f(x) = σ(x)     →  f'(x) = σ(x)(1 - σ(x))   (sigmoid, used in NNs)
f(x) = max(0,x) →  f'(x) = 0 if x<0, 1 if x>0  (ReLU, used in NNs)
```

You won't derive these. PyTorch and TensorFlow compute them automatically.
But you need to *recognize* them when reading code and papers.

---

## Gradients — Derivatives in Multiple Dimensions

A gradient is the multi-variable extension of a derivative.

When your function takes multiple inputs (like a model with thousands of weights),
the gradient is a vector containing the derivative with respect to each input.

```
f(x, y) = x² + 2y²

∂f/∂x = 2x    (derivative with respect to x, treating y as constant)
∂f/∂y = 4y    (derivative with respect to y, treating x as constant)

Gradient: ∇f = [∂f/∂x, ∂f/∂y] = [2x, 4y]
```

At the point (3, 1): ∇f = [6, 4]

**The gradient vector points in the direction of steepest increase.**
To go downhill (minimize), move in the direction of **negative gradient**.

---

## Gradient Descent — The Core of All ML Training

```
INTUITION:
You're standing on a mountainous landscape (the loss surface).
You want to reach the lowest valley (minimum loss).
You can't see the whole landscape, but you can feel the slope beneath your feet.
You take a step downhill. Repeat.

MATHEMATICALLY:
w ← w - α × ∇L(w)

where:
  w = current weights
  α = learning rate (how big a step to take)
  ∇L(w) = gradient of loss with respect to weights
```

```python
# Simple gradient descent on f(x) = x²  (minimum at x=0)
x = 10.0          # start far from minimum
learning_rate = 0.1

for step in range(50):
    gradient = 2 * x          # derivative of x² is 2x
    x = x - learning_rate * gradient

    if step % 10 == 0:
        print(f"step {step}: x={x:.4f}, loss={x**2:.4f}")

# Output:
# step  0: x=8.0000, loss=64.0000
# step 10: x=1.0737, loss=1.1529
# step 20: x=0.1444, loss=0.0209
# step 30: x=0.0194, loss=0.0004
# step 40: x=0.0026, loss=0.0000
```

The learning rate controls the step size:
- Too large → overshoot, oscillate, diverge
- Too small → takes forever to converge
- Just right → converges smoothly

---

## The Chain Rule — How Neural Networks Learn

The chain rule is the mathematical rule for differentiating *composed* functions.

### Plain English
If A affects B, and B affects C, then:
"How does A affect C?" = "How does A affect B" × "How does B affect C"

```
dC/dA = (dC/dB) × (dB/dA)
```

### Example
```
f(x) = (3x + 2)²

Let g(x) = 3x + 2    →  g'(x) = 3
Let h(u) = u²         →  h'(u) = 2u

f(x) = h(g(x))

f'(x) = h'(g(x)) × g'(x)
      = 2(3x+2)  × 3
      = 6(3x+2)
```

### Why It Matters for Neural Networks

A neural network is many functions composed together:
```
input → layer1 → layer2 → layer3 → output → loss

To find "how does weight in layer1 affect the loss?":
  ∂Loss/∂w₁ = (∂Loss/∂output) × (∂output/∂layer3) × (∂layer3/∂layer2) × (∂layer2/∂layer1) × (∂layer1/∂w₁)
```

This chaining of derivatives is **backpropagation**.
PyTorch/TensorFlow compute this automatically via **automatic differentiation**.
You don't do it by hand. But understanding it means you know why training works.

> **Don't over-simplify this:** the diagram above draws one straight chain, which
> is accurate for a single neuron feeding a single neuron. But a real layer has
> *many* neurons, and a single early weight usually influences the loss through
> **multiple downstream paths at once** — it feeds several hidden neurons, each of
> which feeds several output paths. The real rule (the **multivariate chain rule**)
> says: **sum the contribution over every path.**
> ```
> ∂L/∂w₁ = Σ (over every path p from w₁ to L)  [product of derivatives along path p]
> ```
> This is exactly why `loss.backward()` has to walk the *entire* computation graph
> instead of just one line of neurons — and why a weight can get a large gradient
> even if any single path through the network is weak, simply because many small
> contributions add up.

### A Full Worked Example — Forward Pass, Then Backward Pass, By Hand

This ties directly into the mini network from Lesson 02. One input feature `x`,
one hidden neuron with ReLU, one output, and mean-squared-error loss against a
target `y = 1.0`.

```
FORWARD PASS
  x = 2.0                        (input)
  w1 = 0.5, b1 = 0.0             (hidden layer params)
  z1 = w1*x + b1 = 1.0           (pre-activation)
  h  = ReLU(z1) = max(0, z1) = 1.0   (hidden activation)
  w2 = 0.8, b2 = 0.0             (output layer params)
  y_pred = w2*h + b2 = 0.8       (prediction)
  L = (y_pred - y)^2 = (0.8 - 1.0)^2 = 0.04   (squared error loss)

BACKWARD PASS — apply the chain rule, one step at a time
  ∂L/∂y_pred = 2*(y_pred - y) = 2*(0.8-1.0) = -0.4

  ∂y_pred/∂w2 = h = 1.0
  ∂L/∂w2 = ∂L/∂y_pred * ∂y_pred/∂w2 = -0.4 * 1.0 = -0.4

  ∂y_pred/∂h = w2 = 0.8
  ∂L/∂h = ∂L/∂y_pred * ∂y_pred/∂h = -0.4 * 0.8 = -0.32

  ∂h/∂z1 = 1  (since z1 > 0, ReLU's derivative is 1 here — it would be 0 if z1 < 0)
  ∂L/∂z1 = ∂L/∂h * ∂h/∂z1 = -0.32 * 1 = -0.32

  ∂z1/∂w1 = x = 2.0
  ∂L/∂w1 = ∂L/∂z1 * ∂z1/∂w1 = -0.32 * 2.0 = -0.64

UPDATE (learning rate = 0.1)
  w1 ← w1 - 0.1 * (-0.64) = 0.5 + 0.064 = 0.564
  w2 ← w2 - 0.1 * (-0.4)  = 0.8 + 0.04  = 0.840
```

Notice `∂L/∂w1` (-0.64) is *larger in magnitude* than `∂L/∂w2` (-0.4) even though
`w1` is "further away" from the loss — because the chain rule multiplies by `x=2.0`
along the way. Gradients aren't about distance from the output; they're about how
much every step in the chain amplifies or shrinks the signal. Verify this in code:

```python
import torch
x = torch.tensor(2.0)
y = torch.tensor(1.0)
w1 = torch.tensor(0.5, requires_grad=True)
w2 = torch.tensor(0.8, requires_grad=True)

z1 = w1 * x
h = torch.relu(z1)
y_pred = w2 * h
loss = (y_pred - y) ** 2
loss.backward()

print(w1.grad, w2.grad)   # tensor(-0.6400) tensor(-0.4000) — matches the hand calculation
```

### Loss Landscapes Aren't Simple Bowls

The 2D bowl pictures earlier in this lesson are useful for intuition, but a real
model has millions of weights — its loss surface lives in millions of dimensions.
A few things change at that scale:

- **Saddle points are far more common than true local minima.** In high dimensions,
  a point that's a minimum along *every* direction simultaneously is statistically
  rare. Most "stuck" points are saddles — flat in some directions, sloped in others.
- **This is actually good news.** Plain gradient descent can stall at a saddle, but
  the *noise* in stochastic gradient descent (using random mini-batches instead of
  the full dataset) tends to knock the optimizer off saddle points and keep it moving.
- **You rarely need the global minimum.** In practice, many different "good enough"
  low-loss regions generalize similarly well. The goal of training isn't to find
  *the* minimum — it's to find *a* minimum that predicts well on new data.

---

## Automatic Differentiation — PyTorch's autograd

You never compute gradients manually in practice. PyTorch tracks operations and
computes gradients automatically.

```python
import torch

# Create a tensor with gradient tracking enabled
x = torch.tensor([2.0], requires_grad=True)

# Define a computation
y = x ** 2 + 3 * x + 5    # y = x² + 3x + 5

# Compute gradient: dy/dx = 2x + 3
y.backward()               # PyTorch computes all gradients automatically

print(x.grad)              # tensor([7.])  — 2(2) + 3 = 7
# This is exactly 2x+3 evaluated at x=2
```

For a neural network:
```python
loss.backward()    # computes ∂loss/∂w for EVERY weight in the network
optimizer.step()   # updates every weight: w = w - lr × ∂loss/∂w
```

Two lines. That's the entire training loop. PyTorch computes millions of
gradients for you via the chain rule.

---

## Partial Derivatives — Reading ML Notation

ML papers use this notation constantly:

```
∂L/∂w    "partial derivative of Loss with respect to weight w"
         = how much does the loss change when we change w slightly?

∇L       "gradient of L" = vector of all partial derivatives
         = [∂L/∂w₁, ∂L/∂w₂, ..., ∂L/∂wₙ]
```

When you see ∂L/∂w in a paper, it just means:
*"how sensitive is the loss to this particular weight?"*

High |∂L/∂w| → this weight strongly affects the loss → big update during training
Low  |∂L/∂w| → this weight barely matters → small update

---

## Key Gradient Properties for ML Intuition

```
1. GRADIENT DIRECTION
   ∇f points toward steepest increase.
   -∇f points toward steepest decrease.
   We subtract the gradient to minimize.

2. GRADIENT AT MINIMUM
   At a minimum: ∇f = 0 (all partial derivatives = 0)
   Training converges when gradients approach zero.

3. VANISHING GRADIENTS (Deep Networks Problem)
   Chain rule = product of many terms.
   If each term < 1, the product shrinks exponentially.
   After 20 layers: gradient ≈ 0.9^20 ≈ 0.12 (nearly gone)
   Weights in early layers barely update → slow learning.
   Solution: ReLU activations + careful initialization (Lesson 12).

4. EXPLODING GRADIENTS (Opposite Problem)
   If each term > 1, product grows exponentially.
   Gradient becomes NaN. Training diverges.
   Solution: Gradient clipping (cap gradient magnitude at a threshold).
```

---

## Summary

- Derivative = slope at a point = how output changes w.r.t. input change
- Gradient = multi-dimensional derivative = vector of partial derivatives
- Gradient points uphill → go downhill by subtracting gradient
- Gradient descent: w ← w - α∇L is the update rule behind ALL ML training
- Chain rule: gradient flows backwards through composed functions → backpropagation
- Real networks branch, so gradients sum over every path from a weight to the loss (multivariate chain rule) — not a single straight chain
- PyTorch autograd computes all gradients automatically via `loss.backward()`
- High-dimensional loss surfaces are full of saddle points, not clean bowls — SGD's noise helps escape them

---

## Check Your Understanding — Q&A

### Q1. The loss is 3.4 and the gradient of the loss w.r.t. weight w is 2.5. Learning rate is 0.01. What is the new value of w if w was 1.0?

**Answer:** w ← w - lr × gradient = 1.0 - 0.01 × 2.5 = 1.0 - 0.025 = **0.975**

The gradient was positive (2.5), meaning increasing w increases the loss.
So we decreased w slightly. Correct direction.

---

### Q2. What does it mean when the gradient is zero during training?

**Answer:** The model is at a stationary point — a local minimum, global minimum, or saddle
point. Gradient descent stops updating weights when gradients are zero.
In practice, training usually stops before exactly zero — we stop when loss stops
improving meaningfully (convergence criterion).

---

### Q3. Why does deep learning use ReLU instead of sigmoid for hidden layers?

**Answer:** Sigmoid's derivative is σ(x)(1-σ(x)), which is at most 0.25 and approaches
0 for large or small x (saturation). When multiplied through many layers via chain rule,
gradients vanish exponentially. ReLU's derivative is either 0 or 1 — for positive inputs,
gradient passes through unchanged. This prevents vanishing gradients in deep networks.

---

### Q4. What does `loss.backward()` actually do in PyTorch?

**Answer:** It applies the chain rule automatically to compute ∂loss/∂w for every weight w
in the network. PyTorch tracks every operation performed on tensors. `backward()` traverses
this computation graph in reverse (from output to input) and multiplies gradients at each
step. After `backward()`, every weight tensor's `.grad` attribute contains its gradient.

---

## Hands-On Practice Tasks

### Task 1 — Numerical Gradient: See the Derivative Concretely

```python
import numpy as np

# Compute derivative of f(x) = x^3 - 2x^2 + x numerically
def f(x):
    return x**3 - 2*x**2 + x

def numerical_gradient(f, x, h=1e-5):
    """Approximate df/dx at point x using finite differences."""
    return (f(x + h) - f(x - h)) / (2 * h)   # central difference

def analytical_gradient(x):
    """True derivative: d/dx (x^3 - 2x^2 + x) = 3x^2 - 4x + 1"""
    return 3*x**2 - 4*x + 1

# Compare at several points
for x in [0.0, 0.5, 1.0, 2.0, -1.0]:
    numerical  = numerical_gradient(f, x)
    analytical = analytical_gradient(x)
    error = abs(numerical - analytical)
    print(f"x={x:5.1f}  numerical={numerical:8.5f}  analytical={analytical:8.5f}  error={error:.2e}")

# CHALLENGE: What does it mean when the gradient is zero?
# Find the x values where analytical_gradient(x) = 0
# (Hint: these are the local minima/maxima of f)
```

---

### Task 2 — Gradient Descent from Scratch: Find the Minimum

```python
import numpy as np
import matplotlib.pyplot as plt

def f(x):
    return (x - 3)**2 + 5   # minimum at x=3, f(3)=5

def grad_f(x):
    return 2 * (x - 3)      # analytical gradient

# Gradient descent with tracking
learning_rate = 0.1
x = 10.0     # start far from minimum
history = [x]

for step in range(50):
    grad = grad_f(x)
    x = x - learning_rate * grad
    history.append(x)

print(f"Converged to x={x:.6f} (true minimum: x=3.0)")
print(f"f(x)={f(x):.6f} (true minimum: f=5.0)")

# Visualize convergence
plt.figure(figsize=(12, 4))

# Left: function and path
x_range = np.linspace(-1, 12, 300)
plt.subplot(1, 2, 1)
plt.plot(x_range, [f(xi) for xi in x_range], 'b-', lw=2, label='f(x)')
plt.plot(history, [f(xi) for xi in history], 'ro-', ms=4, label='GD path')
plt.axvline(3, color='g', linestyle='--', label='True minimum')
plt.xlabel('x'); plt.ylabel('f(x)'); plt.legend(); plt.title('Gradient Descent Path')

# Right: loss over steps
plt.subplot(1, 2, 2)
plt.plot([f(xi) for xi in history], 'b-o', ms=4)
plt.xlabel('Step'); plt.ylabel('f(x)'); plt.title('Loss Convergence')
plt.yscale('log')

plt.tight_layout()
plt.savefig('gradient_descent.png', dpi=100, bbox_inches='tight')

# CHALLENGE 1: Try lr=0.01, 0.5, 1.0, 2.0. What happens at lr=2.0? Why?
# CHALLENGE 2: Change the starting point to x=-100. How many steps to converge?
# CHALLENGE 3: Add momentum: v = 0.9*v + lr*grad; x = x - v. Is it faster?
```

---

### Task 3 — PyTorch Autograd: Verify the Chain Rule

```python
import torch

# Build a computation graph and verify gradients manually
x = torch.tensor([2.0], requires_grad=True)

# Forward: f(x) = (3x + 2)^2
z = 3*x + 2          # z = 3x + 2
y = z ** 2           # y = z^2

y.backward()

# Manual calculation:
# dy/dx = dy/dz * dz/dx
# dy/dz = 2z = 2*(3*2+2) = 2*8 = 16
# dz/dx = 3
# dy/dx = 16 * 3 = 48
print(f"PyTorch computed dy/dx: {x.grad.item()}")
print(f"Manual calculation:     48")
assert x.grad.item() == 48.0

# Now a more complex case
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)

# f(x) = sum(exp(x) * x^2)
y = (torch.exp(x) * x**2).sum()
y.backward()

# Manual: d/dxi [exp(xi) * xi^2] = exp(xi)*xi^2 + exp(xi)*2*xi = exp(xi)*(xi^2 + 2*xi)
manual_grad = torch.exp(x.detach()) * (x.detach()**2 + 2*x.detach())
print(f"\nPyTorch grad: {x.grad}")
print(f"Manual grad:  {manual_grad}")
print(f"Match: {torch.allclose(x.grad, manual_grad)}")

# CHALLENGE: compute the gradient of a 3-layer network manually, then verify with autograd
```

---

### Task 4 — Learning Rate Sensitivity: See Why It Matters

```python
import numpy as np
import matplotlib.pyplot as plt

def loss(w):
    """Loss surface: elongated bowl with steep and shallow directions."""
    return 100 * w[0]**2 + w[1]**2    # 100x steeper in direction 0

def grad_loss(w):
    return np.array([200 * w[0], 2 * w[1]])

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
learning_rates = [0.001, 0.009, 0.011]
titles = ['Too small (slow)', 'Just right', 'Too large (diverges)']

for ax, lr, title in zip(axes, learning_rates, titles):
    w = np.array([1.0, 1.0])
    history = [w.copy()]
    losses = [loss(w)]

    for _ in range(100):
        w = w - lr * grad_loss(w)
        history.append(w.copy())
        losses.append(loss(w))
        if loss(w) > 1e6:   # diverging
            break

    ax.plot(losses[:50])
    ax.set_title(f'{title}\nlr={lr}')
    ax.set_xlabel('Step')
    ax.set_ylabel('Loss')
    ax.set_yscale('log' if losses[-1] < 1 else 'linear')

plt.tight_layout()
plt.savefig('learning_rate_sensitivity.png', dpi=100, bbox_inches='tight')
print("Saved learning_rate_sensitivity.png")

# KEY INSIGHT: The optimal lr depends on the curvature of the loss surface.
# Adaptive optimizers (Adam, RMSProp) solve this by adjusting lr per parameter.
# This is why Adam is the default for neural networks.
```

---

## What Top 1% Engineers Know

**1. Gradient is not "the error" — it's the sensitivity.**
A gradient of +2.5 on weight W means: increasing W by ε increases loss by 2.5ε.
It doesn't mean W is wrong by 2.5. This distinction matters when debugging training.

**2. The learning rate is the most impactful hyperparameter.**
Before tuning architecture, regularization, or batch size — tune the learning rate.
A factor of 3× often makes the difference between converging and not converging.
Start with lr=1e-3 for Adam, lr=0.1 for SGD, and binary search from there.

**3. Watch for the signs of gradient problems before they get worse.**
- Loss is NaN after N steps → exploding gradient. Add gradient clipping immediately.
- Loss doesn't decrease at all → vanishing gradient OR learning rate too small.
- Loss decreases then plateaus → may be stuck in local minimum or lr needs decay.

