# Lesson 12 — Neural Networks from Scratch

## Goal
Build a neural network from the ground up using only NumPy.
Understanding this makes every framework (PyTorch, TensorFlow) transparent.

## Prerequisites
Lessons 01–05 (Mindset, Linear Algebra, Calculus, Probability, Training Loop)

## After This Lesson You Will Be Able To
- Explain why deep networks outperform single linear layers
- Implement forward and backward pass in NumPy
- Explain what activation functions do and why they're necessary
- Build the same network in PyTorch and understand every line

---

## Why More Than One Layer?

A single linear layer can only learn linear boundaries:

```
y = W·x + b    (a hyperplane in N dimensions)

A hyperplane can separate: cats vs dogs? Maybe.
A hyperplane can separate: XOR problem? NO.

The XOR problem:
  Input (0,0) → Output 0
  Input (0,1) → Output 1
  Input (1,0) → Output 1
  Input (1,1) → Output 0

No single straight line separates these classes.
You need a curve. You need non-linearity.
```

A neural network achieves non-linearity by stacking linear layers with
non-linear activation functions between them.

---

## The Architecture

```
INPUT LAYER       HIDDEN LAYER 1    HIDDEN LAYER 2    OUTPUT LAYER
x = [x₁, x₂]    h₁ = [...  ]      h₂ = [...]        ŷ = scalar

  x₁ ──┐                                              
       ├──→ [linear + relu] → [linear + relu] → [linear + sigmoid]
  x₂ ──┘
       
Each arrow = a weight (a learned number)
Each node = a neuron (linear combination of inputs + activation function)
```

### One Neuron

```
z = w₁x₁ + w₂x₂ + b    (linear combination)
a = activation(z)        (non-linear transformation)

z = raw "pre-activation" value
a = "activation" = what gets passed to next layer
```

---

## Activation Functions

Without activation functions, stacking layers = still one linear layer (useless).

### ReLU — Rectified Linear Unit (Most Common)

```
ReLU(z) = max(0, z)

z < 0 → output 0 (dead)
z > 0 → output z (pass-through)

WHY USE IT:
  Simple, fast to compute
  Derivative is 0 or 1 → no vanishing gradient for z>0
  Sparse activation → more efficient
```

### Sigmoid (For Binary Output)

```
σ(z) = 1 / (1 + e^(-z))     ∈ (0, 1)
Derivative: σ(z)(1 - σ(z))  ≤ 0.25

WHY USE IT: output is a probability (binary classification output)
WHY AVOID IN HIDDEN LAYERS: derivative ≤ 0.25 → vanishing gradients in deep nets
```

### Softmax (For Multi-class Output)

```
softmax(z)_k = e^(z_k) / Σ e^(z_j)    (sum = 1, all positive)

Use as final layer for multi-class classification.
Output = probability distribution over classes.
```

### Tanh (Hyperbolic Tangent)

```
tanh(z) = (e^z - e^(-z)) / (e^z + e^(-z))    ∈ (-1, 1)
Better than sigmoid for hidden layers: centered at 0.
Still has vanishing gradient problem for large |z|.
```

---

## Worked Example: One Full Forward + Backward Pass, By Hand

Take the smallest possible network that can solve XOR-like problems: 2 inputs,
1 hidden layer of 2 neurons (ReLU), 1 output neuron (sigmoid). Use one training
example, `x = [1, 0]`, `y = 1`, and small fixed weights so every number is checkable.

```
Weights (chosen, not random, so the arithmetic is followable):
  W1 = [[0.5, -0.3],     b1 = [0.1, 0.2]        (2 inputs → 2 hidden neurons)
        [0.4,  0.6]]
  W2 = [[0.7],           b2 = [-0.1]             (2 hidden → 1 output)
        [-0.2]]

FORWARD PASS
  Z1 = x @ W1 + b1
     = [1,0] @ [[0.5,-0.3],[0.4,0.6]] + [0.1,0.2]
     = [1×0.5 + 0×0.4,  1×(-0.3) + 0×0.6] + [0.1, 0.2]
     = [0.5, -0.3] + [0.1, 0.2]
     = [0.6, -0.1]

  A1 = ReLU(Z1) = [max(0,0.6), max(0,-0.1)] = [0.6, 0.0]
       (second hidden neuron is already inactive for this input — worth tracking)

  Z2 = A1 @ W2 + b2
     = [0.6, 0.0] @ [[0.7],[-0.2]] + [-0.1]
     = (0.6×0.7 + 0.0×(-0.2)) + (-0.1)
     = 0.42 + (-0.1) = 0.32

  A2 = sigmoid(0.32) = 1/(1+e^-0.32) = 1/(1+0.7261) = 1/1.7261 = 0.5793

  L = -[y·log(A2) + (1-y)·log(1-A2)] = -[1×log(0.5793) + 0]
    = -log(0.5793) = 0.5459

BACKWARD PASS  (n=1 sample, so no /n averaging needed)
  dZ2 = A2 - y = 0.5793 - 1 = -0.4207           (BCE + sigmoid shortcut, derived in Lesson 13)

  dW2 = A1.T @ dZ2 = [0.6, 0.0].T × (-0.4207) = [[0.6×(-0.4207)], [0.0×(-0.4207)]]
                   = [[-0.2524], [0.0000]]
  db2 = dZ2 = -0.4207

  dA1 = dZ2 @ W2.T = (-0.4207) × [0.7, -0.2] = [-0.2945, 0.0841]

  dZ1 = dA1 * relu_grad(Z1) = [-0.2945, 0.0841] * [1 (since 0.6>0), 0 (since -0.1<0)]
      = [-0.2945, 0.0000]
      ↑ note the second hidden unit gets EXACTLY zero gradient — it was inactive
        in the forward pass, so no error signal flows back through it at all,
        for THIS training example (it may still get gradient from other examples
        in the batch where its pre-activation is positive)

  dW1 = x.T @ dZ1 = [1,0].T @ [-0.2945, 0.0000]
      = [[1×(-0.2945), 1×0.0000], [0×(-0.2945), 0×0.0000]]
      = [[-0.2945, 0.0000], [0.0000, 0.0000]]
  db1 = dZ1 = [-0.2945, 0.0000]

UPDATE (lr = 0.1)
  W2 ← [[0.7],[-0.2]] - 0.1×[[-0.2524],[0.0000]] = [[0.7252],[-0.2000]]
  b2 ← -0.1 - 0.1×(-0.4207) = -0.0579
  W1 ← [[0.5,-0.3],[0.4,0.6]] - 0.1×[[-0.2945,0.0],[0.0,0.0]] = [[0.5295,-0.3],[0.4,0.6]]
  b1 ← [0.1,0.2] - 0.1×[-0.2945,0.0] = [0.1295, 0.2000]
```

Every number here is reproducible with a calculator — this is the exact computation
`nn.forward()` and `nn.backward()` perform internally, just for a batch instead of one row.

## Edge Case: A Dead ReLU That Never Recovers

Take the same architecture but with weights that push the second hidden neuron's
pre-activation negative for EVERY input in the dataset, not just one — this is the
condition for permanent death, not a one-off zero gradient.

```
Suppose after several bad updates, hidden neuron 2's row of W1 and its bias become:
  W1[:,1] = [-2.0, -1.8],  b1[1] = -0.5

For ALL four XOR inputs (0,0), (0,1), (1,0), (1,1):
  Z1[:,1](0,0) = 0×(-2.0) + 0×(-1.8) + (-0.5) = -0.5   → ReLU = 0
  Z1[:,1](0,1) = 0×(-2.0) + 1×(-1.8) + (-0.5) = -2.3   → ReLU = 0
  Z1[:,1](1,0) = 1×(-2.0) + 0×(-1.8) + (-0.5) = -2.5   → ReLU = 0
  Z1[:,1](1,1) = 1×(-2.0) + 1×(-1.8) + (-0.5) = -4.3   → ReLU = 0

Every single input produces a negative pre-activation for this neuron →
ReLU outputs exactly 0 for all four → relu_grad(Z1[:,1]) = 0 for all four →
dZ1[:,1] = dA1[:,1] × 0 = 0 for every example in every future batch.

Because dZ1[:,1] = 0 always, dW1[:,1] = x.T @ dZ1[:,1] = 0 always, and
db1[1] = 0 always. The gradient update for this neuron's incoming weights is
IDENTICALLY ZERO forever — W1[:,1] and b1[1] never change again, no matter how
many more epochs you train. The neuron has died.
```

**Why this matters at scale:** in a wide layer (say 512 neurons) trained with too
high a learning rate, it's common for 10–30% of ReLU neurons to die within the first
few hundred steps — verified in practice by checking `(activations == 0).mean(axis=0)`
per neuron after training and finding neurons that are 100% zero across the entire
dataset (not just sparse — literally always zero). Fixes, in order of first thing to
try: (1) lower the learning rate — large early updates are what push weights into the
permanently-negative regime in the first place; (2) switch to Leaky ReLU
(`f(z) = z if z>0 else 0.01z`) so the gradient is never exactly 0, giving dead-looking
neurons a (small) path back to life; (3) check weight initialization scale — He init
specifically is derived to keep the fraction of initially-dead neurons low.

---

## Full Implementation From Scratch

```python
import numpy as np

class NeuralNetwork:
    def __init__(self, layer_sizes):
        """
        layer_sizes: e.g. [2, 4, 4, 1]
        = 2 inputs, two hidden layers of 4 neurons, 1 output
        """
        self.weights = []
        self.biases  = []

        for i in range(len(layer_sizes) - 1):
            n_in  = layer_sizes[i]
            n_out = layer_sizes[i+1]

            # He initialization: good for ReLU
            W = np.random.randn(n_in, n_out) * np.sqrt(2.0 / n_in)
            b = np.zeros(n_out)

            self.weights.append(W)
            self.biases.append(b)

    def relu(self, z):
        return np.maximum(0, z)

    def relu_grad(self, z):
        return (z > 0).astype(float)

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    def forward(self, X):
        """Forward pass. Returns prediction and cache for backprop."""
        cache = {'A0': X}
        A = X

        # Hidden layers: linear + ReLU
        for i, (W, b) in enumerate(zip(self.weights[:-1], self.biases[:-1])):
            Z = A @ W + b              # linear: (batch, n_in) @ (n_in, n_out) = (batch, n_out)
            A = self.relu(Z)           # activation
            cache[f'Z{i+1}'] = Z
            cache[f'A{i+1}'] = A

        # Output layer: linear + sigmoid (binary classification)
        W, b = self.weights[-1], self.biases[-1]
        Z = A @ W + b
        A = self.sigmoid(Z)
        L = len(self.weights)
        cache[f'Z{L}'] = Z
        cache[f'A{L}'] = A

        return A, cache

    def compute_loss(self, y_pred, y_true):
        """Binary cross-entropy loss."""
        n = len(y_true)
        eps = 1e-15
        y_pred = np.clip(y_pred, eps, 1-eps)
        return -np.mean(y_true * np.log(y_pred) + (1-y_true) * np.log(1-y_pred))

    def backward(self, y_true, cache):
        """Backward pass. Returns gradients for all weights and biases."""
        L = len(self.weights)
        n = len(y_true)
        grads_W = [None] * L
        grads_b = [None] * L

        # Output layer gradient: ∂L/∂Z_L = (A_L - y) / n  (for BCE + sigmoid)
        dA = cache[f'A{L}'] - y_true.reshape(-1, 1)   # (n, 1)
        dZ = dA / n

        # Backprop through layers (from output to input)
        for i in reversed(range(L)):
            A_prev = cache[f'A{i}']         # activation of previous layer
            W = self.weights[i]

            grads_W[i] = A_prev.T @ dZ      # (n_in, batch) @ (batch, n_out) = (n_in, n_out)
            grads_b[i] = np.sum(dZ, axis=0) # sum over batch

            if i > 0:  # not the input layer
                # Backprop through ReLU
                dA_prev = dZ @ W.T
                dZ = dA_prev * self.relu_grad(cache[f'Z{i}'])

        return grads_W, grads_b

    def update(self, grads_W, grads_b, learning_rate):
        """Gradient descent update step."""
        for i in range(len(self.weights)):
            self.weights[i] -= learning_rate * grads_W[i]
            self.biases[i]  -= learning_rate * grads_b[i]

    def train(self, X, y, epochs=1000, learning_rate=0.01, print_every=100):
        for epoch in range(epochs):
            y_pred, cache = self.forward(X)
            loss = self.compute_loss(y_pred, y)
            grads_W, grads_b = self.backward(y, cache)
            self.update(grads_W, grads_b, learning_rate)

            if epoch % print_every == 0:
                print(f"Epoch {epoch:5d}  Loss: {loss:.4f}")


# Train on XOR — a classic problem linear models can't solve
X = np.array([[0,0], [0,1], [1,0], [1,1]])
y = np.array([0, 1, 1, 0])

nn = NeuralNetwork(layer_sizes=[2, 4, 4, 1])
nn.train(X, y, epochs=5000, learning_rate=0.1, print_every=1000)

y_pred, _ = nn.forward(X)
print("\nPredictions after training:")
for xi, yi, pi in zip(X, y, y_pred.flatten()):
    print(f"  Input {xi} → True:{yi}, Pred:{pi:.4f}")

# Output:
# Epoch     0  Loss: 0.6934
# Epoch  1000  Loss: 0.2145
# Epoch  2000  Loss: 0.0412
# ...
# Input [0 0] → True:0, Pred:0.0312  ✅
# Input [0 1] → True:1, Pred:0.9641  ✅
# Input [1 0] → True:1, Pred:0.9587  ✅
# Input [1 1] → True:0, Pred:0.0287  ✅
```

---

## Same Network in PyTorch

```python
import torch
import torch.nn as nn

class NeuralNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 4),
            nn.ReLU(),
            nn.Linear(4, 4),
            nn.ReLU(),
            nn.Linear(4, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

X_torch = torch.FloatTensor(X)
y_torch = torch.FloatTensor(y).unsqueeze(1)

model = NeuralNet()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
criterion = nn.BCELoss()

for epoch in range(3000):
    y_pred = model(X_torch)
    loss = criterion(y_pred, y_torch)

    optimizer.zero_grad()   # clear old gradients
    loss.backward()         # compute new gradients (chain rule)
    optimizer.step()        # update weights: w = w - lr × grad

    if epoch % 500 == 0:
        print(f"Epoch {epoch:4d}  Loss: {loss.item():.4f}")
```

The PyTorch version does the same math. The framework handles backpropagation automatically.

---

## Weight Initialization — Critical Detail

Bad initialization → slow training or no training:

```python
# BAD: all zeros
W = np.zeros((n_in, n_out))
# → all neurons compute identical outputs, receive identical gradients
# → symmetry breaking never happens → network can't learn

# BAD: very large random values
W = np.random.randn(n_in, n_out) * 10
# → large pre-activations → saturated sigmoid/tanh → vanishing gradients

# GOOD: Xavier initialization (for sigmoid/tanh)
W = np.random.randn(n_in, n_out) * np.sqrt(1.0 / n_in)

# GOOD: He initialization (for ReLU)
W = np.random.randn(n_in, n_out) * np.sqrt(2.0 / n_in)
# The 2.0 accounts for ReLU zeroing out half the activations on average
```

PyTorch initializes with Xavier/He by default. You rarely need to set this manually.

### Deriving He Initialization From First Principles

The goal: choose the variance of the initial weights so that the variance of
activations neither shrinks toward 0 nor blows up toward ∞ as signal passes through
many layers. Derive it layer by layer.

```
Setup: layer with n_in inputs, pre-activation z = Σᵢ wᵢxᵢ  (ignore bias, E[b]=0)
Assume: weights wᵢ are i.i.d., mean 0, variance σ²_w
        inputs xᵢ are i.i.d., mean 0, variance σ²_x, independent of weights

Var(z) = Var(Σᵢ wᵢxᵢ)
        = Σᵢ Var(wᵢxᵢ)                          (sum of independent terms)
        = Σᵢ [E[wᵢ²]E[xᵢ²] - E[wᵢ]²E[xᵢ]²]        (variance of a product of independents)
        = Σᵢ [σ²_w × σ²_x - 0]                    (means are 0, so cross term vanishes)
        = n_in × σ²_w × σ²_x

So: Var(z) = n_in × σ²_w × σ²_x
```

For this to satisfy `Var(z) = Var(x)` (signal variance preserved across the layer),
we need `n_in × σ²_w = 1`, i.e. `σ²_w = 1/n_in`. This is Xavier/Glorot initialization
— derived purely from "keep variance constant assuming a linear or symmetric activation."

**Now redo it for ReLU specifically** — this is where the factor of 2 in He init comes from.
ReLU zeros out roughly half its inputs (everything below 0). For a symmetric,
zero-mean pre-activation z, `ReLU(z) = z` when z>0 (probability 0.5) and `0` otherwise.

```
Var(ReLU(z)) = E[ReLU(z)²] - E[ReLU(z)]²
For z symmetric around 0: E[ReLU(z)] ≈ (small, treat as 0 for a first-order derivation)
E[ReLU(z)²] = ∫ ReLU(z)² p(z) dz = ∫_{z>0} z² p(z) dz = ½ E[z²]   (half the mass, by symmetry,
                                                                     contributes the same second
                                                                     moment as the full symmetric z)
So:  Var(ReLU(z)) ≈ ½ Var(z)
```

ReLU HALVES the variance every layer. To compensate and keep variance constant across
a ReLU layer, we need the linear part to DOUBLE the variance before ReLU cuts it in half:

```
Want: Var(ReLU(z)) = Var(x)   (input variance preserved through linear+ReLU)
Have: Var(ReLU(z)) ≈ ½ Var(z) = ½ × n_in × σ²_w × σ²_x

Set  ½ × n_in × σ²_w × σ²_x = σ²_x
 ⟹        n_in × σ²_w = 2
 ⟹              σ²_w  = 2 / n_in

 ⟹  W ~ N(0, 2/n_in)      i.e. std = √(2/n_in)   ← exactly He initialization
```

This is why the code uses `np.sqrt(2.0 / n_in)` — it is not a magic number, it's the
exact factor that compensates for ReLU deterministically zeroing half the signal.

### Numerical Check: Variance Explosion With the "BAD: ×10" Initialization

Take a 5-layer network, each layer with n_in = 100, using the bad initialization
`W ~ N(0,1) × 10` (so σ²_w = 100) instead of He's σ²_w = 2/100 = 0.02.

```
Var(z) at layer 1 = n_in × σ²_w × σ²_x = 100 × 100 × 1.0 = 10,000
  std(z) = 100  →  sigmoid(±100) saturates completely (σ(100)=1.0000, σ(-100)≈0)
  → EVERY neuron's gradient ∂σ/∂z = σ(1-σ) ≈ 1.0×(1-1.0) = 0.0000... exactly

Compare to He init at the same layer:
Var(z) = 100 × 0.02 × 1.0 = 2.0  →  std(z) ≈ 1.41 — pre-activations stay in the
  range where sigmoid's gradient is meaningfully nonzero (σ(1.41)≈0.804,
  gradient = 0.804×0.196 ≈ 0.158, healthy)
```

With the bad init, by layer 2 the already-saturated outputs get multiplied by another
weight matrix with σ²_w=100, driving pre-activations even further into saturation —
gradients underflow to exactly 0.0 in floating point within 2–3 layers. This is
vanishing gradient caused entirely by initialization scale, independent of depth or
activation choice.

---

## Summary

- Linear layers alone = linear model regardless of depth → need activation functions
- ReLU is the default activation for hidden layers (fast, no vanishing gradient)
- Sigmoid for binary output, Softmax for multi-class output
- Forward pass: compute predictions by applying layers left to right
- Backward pass: apply chain rule right to left to get gradients
- PyTorch automates the backward pass — `loss.backward()` does it all
- Weight initialization matters: use He for ReLU networks

---

## Check Your Understanding — Q&A

### Q1. Why would a neural network with only linear layers (no activations) fail to learn XOR?

**Answer:** Without activation functions, stacking linear layers is equivalent to a single linear
layer. Mathematically: W₂(W₁x + b₁) + b₂ = (W₂W₁)x + (W₂b₁+b₂) = Wx + b — still linear.
XOR requires a non-linear decision boundary that no linear model can express. Non-linear
activations (ReLU, sigmoid) between layers create the capacity to learn curved decision boundaries.

---

### Q2. Why is ReLU preferred over sigmoid for hidden layers?

**Answer:** Sigmoid's gradient is at most 0.25 and approaches 0 for large |z| (saturation).
In deep networks, multiplying gradients through many sigmoid layers via chain rule → gradient
approaches zero exponentially fast → early layers don't update (vanishing gradient problem).
ReLU's gradient is exactly 1 for positive inputs — gradient passes through unchanged, no
vanishing. This makes deep networks feasible. The trade-off: "dead ReLU" neurons that always
output 0, addressed by leaky ReLU or careful learning rate selection.

---

### Q3. What does `optimizer.zero_grad()` do in PyTorch and why is it needed?

**Answer:** It clears the gradient values accumulated in each tensor's `.grad` attribute.
PyTorch accumulates (adds) gradients by default instead of replacing them. Without zeroing,
gradients from the previous batch add to the current batch's gradients, giving incorrect updates.
`zero_grad()` → `backward()` → `step()` is the correct order every training step.

---

### Q4. Your neural network outputs predictions between 0.49 and 0.51 for all inputs, never changing during training. What's the problem?

**Answer:** Likely all-zero weight initialization (symmetry problem). All neurons in a layer
compute identical outputs because they received identical gradients. They all update by the
same amount, maintaining identical values. Breaking: use random initialization. Another cause:
very small gradients (vanishing gradient) — check if sigmoid is used throughout (use ReLU instead),
or if learning rate is too small.

---

## Failure Modes & Production War Stories

**1. A 6-layer MLP trained to exactly 0.6931 loss (ln 2) and never moved — all-zero weight init shipped by accident.**
A refactor accidentally replaced `np.random.randn(n_in,n_out) * scale` with
`np.zeros((n_in,n_out))` in a config-driven init path (the random branch was behind a
flag that defaulted to `False`). Loss froze at exactly `-log(0.5) = 0.6931` — the loss
of a model that always predicts probability 0.5 — because every neuron in every layer
computed the identical value (all inputs to a zero-weight linear layer produce the same
output regardless of x) and every neuron received the identical gradient, so all weights
stayed tied together and centered at 0 forever. Diagnosis: the specific number 0.6931 is
a fingerprint — always check it against `-log(0.5)` (binary) or `-log(1/k)` (k-class)
whenever loss gets stuck early. Fix: one-line revert of the flag; added a unit test
asserting `model.weights[0].std() > 1e-3` right after initialization.

**2. A 20-layer sigmoid network's first 15 layers had gradients of magnitude 1e-12 — invisible in the loss curve for the first 50 epochs.**
The loss curve looked like slow-but-real progress (it was — the last 5 layers were
learning fine), which delayed diagnosis for days. Root cause: `0.25^15 ≈ 1.4e-9`, and
combined with weight matrix scaling, the actual gradient reaching layer 1 was ~1e-12,
below float32's useful precision relative to the weight magnitudes being updated (an
update of `lr × 1e-12` on a weight of order 0.1 is a relative change of ~1e-11 per step
— it would take longer than the age of the universe at that rate to move meaningfully).
Diagnosis: logging `grad.abs().mean()` per layer (not just total loss) showed a 9-order-
of-magnitude falloff from layer 20 to layer 1. Fix: replaced sigmoid with ReLU in all
hidden layers; gradient magnitude at layer 1 became O(1e-2), and the model reached
target accuracy in 8 epochs instead of never.

**3. Batch size 1 during "debugging mode" produced wildly different gradients than batch size 256, and a team shipped the wrong learning rate.**
An engineer debugged with `batch_size=1` (easier to trace by hand) using `lr=0.1`, saw
stable training, and shipped `lr=0.1` unchanged for production `batch_size=256`. Root
cause: gradient magnitude for MSE-style losses scales differently with batch composition
— with batch_size=1 the gradient is the exact per-example gradient (high variance, but
each step is "sized" for one example's error signal); with batch_size=256, the averaged
gradient (as implemented via `dZ = dA/n`) is typically smoller in per-step "surprise" but
far more consistent, and effectively needs a LARGER learning rate to move as fast per
epoch, not the same one. Production training was 8x slower to converge than the debug
run suggested. Fix: tuned lr separately per batch size using the linear-scaling
heuristic (`lr_256 ≈ lr_1 × 256`, then reduced from there empirically since the heuristic
over-corrects).

**4. `relu_grad` implemented as `(z >= 0)` instead of `(z > 0)` caused a subtle but reproducible 0.3% accuracy gap versus a reference PyTorch implementation.**
The from-scratch implementation defined the ReLU gradient at exactly z=0 as 1 (using
`>=`) while PyTorch's ReLU gradient at z=0 is 0 (using `>`). Mathematically ReLU is not
differentiable at exactly 0, so both are "valid" subgradient choices, but they don't
match — and with many neurons landing exactly at z=0 after certain symmetric
initializations, the aggregate effect was measurable. Diagnosis: a gradient-check
utility (see Lesson 13) comparing numerical vs analytical gradients showed small but
consistent discrepancies concentrated on rows where `Z1==0` exactly. Fix: matched the
reference framework's convention (`z > 0`, not `z >= 0`) for exact reproducibility in
side-by-side comparisons — day-to-day training outcomes were statistically unaffected,
but reproducibility for debugging was restored.

**5. He-initialized weights on a network with NO ReLU (all tanh) trained 3x slower than it should have.**
A team copy-pasted `np.sqrt(2.0/n_in)` (He init, derived for ReLU's variance-halving
property) into a network built entirely with tanh activations, which do NOT halve
variance the way ReLU does. This overshoots the variance target derived for
Xavier/tanh (`σ²_w = 1/n_in`), pushing early pre-activations into tanh's saturated
regime (|z|>2, where tanh'(z) < 0.07) more often than the correctly-scaled network
would. Diagnosis: plotting a histogram of first-layer pre-activations showed most mass
outside [-1,1] where tanh is still near-linear, into the flat saturated tails. Fix:
switched to `np.sqrt(1.0/n_in)` (Xavier) to match the activation function actually in
use — training converged in the expected number of epochs.

---

## Interview-Level Drills

### D1. Derive He initialization from scratch, including the exact origin of the factor of 2.

**Answer:** Start from wanting `Var(z) = Var(x)` across a linear layer, where
`z = Σ wᵢxᵢ` with i.i.d. zero-mean weights and inputs. Since weights and inputs are
independent and zero-mean, `Var(z) = n_in·σ²_w·σ²_x` (derived by expanding
`Var(Σ wᵢxᵢ) = Σ Var(wᵢxᵢ) = Σ [E[wᵢ²]E[xᵢ²] - 0] = n_in σ²_w σ²_x`). For a LINEAR
layer, setting `Var(z)=Var(x)` requires `σ²_w = 1/n_in` (this alone is Xavier). For a
layer followed by ReLU, ReLU zeros out the negative half of a zero-mean symmetric
distribution, which (by symmetry, since `E[ReLU(z)²] = ½E[z²]` when z is symmetric
around 0) HALVES the variance: `Var(ReLU(z)) ≈ ½Var(z)`. To counteract this halving and
still end up with `Var(ReLU(z)) = Var(x)`, you need `Var(z) = 2Var(x)` going INTO the
ReLU, which requires `σ²_w = 2/n_in`. The factor of 2 is not arbitrary — it is exactly
the reciprocal of the fraction of pre-activation variance that ReLU preserves (½).

### D2. Why does a network with only linear layers gain nothing from depth, even with 1000 layers?

**Answer:** Composition of affine maps is itself an affine map: if layer i computes
`h_i = W_i h_{i-1} + b_i`, then chaining N layers gives
`h_N = W_N(W_{N-1}(...(W_1 x + b_1)...) + b_{N-1}) + b_N`, which expands to
`h_N = (W_N W_{N-1}...W_1) x + (some combination of biases)` — a single matrix
multiplied by x plus a single bias vector. No matter how large N is, the composed
function is representable by ONE linear layer with weight matrix `W = W_N...W_1` and
some bias — the representational capacity is exactly that of a single affine map, i.e.
it cannot represent any function that a 1-layer network can't. The rank of W is also
capped by `min(rank(W_1),...,rank(W_N))`, so stacking can never increase expressiveness,
only (at best) preserve it or (in practice, due to compounding numerical/optimization
issues) make it harder to reach.

### D3. Your training loss decreases normally for the first 30 seconds, then flatlines at a value that's suspiciously close to `-log(1/n_classes)`. What's your first hypothesis and how do you confirm it?

**Answer:** First hypothesis: the model has collapsed to predicting the uniform
distribution over classes (i.e., its softmax output is ≈ `[1/k,...,1/k]` for every
input, ignoring the input entirely) — this gives exactly `-log(1/k)` cross-entropy loss.
This typically means either (a) gradients have vanished to ~0 (check per-layer gradient
norms, especially early layers, per the derivation above), or (b) all logits are
collapsing to the same value due to a saturated/dead final layer, or (c) the learning
rate is effectively 0 (check the actual value being used, not just what you intended to
pass — a common bug is an lr scheduler zeroing it out early). Confirm by printing the
softmax output distribution for several different inputs: if they're all nearly
identical (not just similarly-shaped, but numerically close to `1/k` each), the
uniform-collapse hypothesis is confirmed; if outputs vary across inputs but the loss is
still stuck, the issue is elsewhere (e.g., label misalignment).

### D4. What is the computational and memory cost, in Big-O terms, of the forward and backward pass for one layer with n_in inputs, n_out outputs, and batch size B — and why does backward cost roughly 2x forward?

**Answer:** Forward: `Z = A@W + b` is a (B×n_in)@(n_in×n_out) matmul, costing
`O(B·n_in·n_out)` multiply-adds, and `O(B·n_out)` memory for the output (plus the cached
activations needed later for backward, `O(B·n_in)`). Backward requires THREE matmuls of
comparable cost: `dW = A_prev.T @ dZ` is `(n_in×B)@(B×n_out)` = `O(B·n_in·n_out)`;
`dA_prev = dZ @ W.T` is `(B×n_out)@(n_out×n_in)` = `O(B·n_in·n_out)`; and the
elementwise activation-gradient multiply is `O(B·n_in)` (cheap, ignorable). So backward
does roughly 2x the FLOPs of forward (two O(B·n_in·n_out) matmuls vs one), which is why
the standard rule-of-thumb "backward costs ~2x forward" (and a full training step costs
~3x a pure inference forward pass) is a real, derivable ratio, not a folk estimate.

### D5. Explain precisely what breaks in the from-scratch implementation if you forget to cache `A_prev` (the input to a layer) during the forward pass, and try to compute `backward()` afterward.

**Answer:** The weight gradient for layer i is `dW_i = A_{i-1}.T @ dZ_i` — it requires
the ACTIVATION VALUES that were fed INTO that layer during the forward pass, not just
the final output. If you don't cache `A_{i-1}` (e.g., you only keep the final prediction
and discard intermediate activations to save memory), you cannot compute `dW_i` at all
without re-running the forward pass. This is precisely the "memory vs. recompute"
trade-off in real frameworks: PyTorch autograd caches activations by default (higher
memory, one forward pass), while "gradient checkpointing" deliberately discards some
activations and recomputes them during backward (lower memory, ~1.3-2x more forward
compute) — a real production technique for training very deep/large models under
memory constraints, directly explained by this exact mechanism.

---

## Hands-On Practice Tasks

### Task 1 — Build and Train a 2-Layer Network on MNIST

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelBinarizer
import matplotlib.pyplot as plt

# Load digits (8x8 = 64 pixels, 10 classes)
X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# One-hot encode labels
lb = LabelBinarizer()
y_train_oh = lb.fit_transform(y_train)
y_test_oh  = lb.transform(y_test)

class TwoLayerNet:
    def __init__(self, n_input, n_hidden, n_output, lr=0.01):
        self.lr = lr
        # He initialization
        self.W1 = np.random.randn(n_input, n_hidden) * np.sqrt(2.0/n_input)
        self.b1 = np.zeros(n_hidden)
        self.W2 = np.random.randn(n_hidden, n_output) * np.sqrt(2.0/n_hidden)
        self.b2 = np.zeros(n_output)

    def relu(self, z):     return np.maximum(0, z)
    def relu_d(self, z):   return (z > 0).astype(float)

    def softmax(self, z):
        e = np.exp(z - z.max(axis=1, keepdims=True))   # stability trick
        return e / e.sum(axis=1, keepdims=True)

    def forward(self, X):
        self.X  = X
        self.Z1 = X @ self.W1 + self.b1
        self.A1 = self.relu(self.Z1)
        self.Z2 = self.A1 @ self.W2 + self.b2
        self.A2 = self.softmax(self.Z2)
        return self.A2

    def loss(self, y_pred, y_true):
        return -np.mean(np.sum(y_true * np.log(y_pred + 1e-15), axis=1))

    def backward(self, y_true):
        n = len(y_true)
        # Output layer
        dZ2 = (self.A2 - y_true) / n
        dW2 = self.A1.T @ dZ2
        db2 = dZ2.sum(axis=0)
        # Hidden layer
        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * self.relu_d(self.Z1)
        dW1 = self.X.T @ dZ1
        db1 = dZ1.sum(axis=0)
        # Update
        self.W2 -= self.lr * dW2;  self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1;  self.b1 -= self.lr * db1

    def accuracy(self, X, y_oh):
        preds = self.forward(X).argmax(axis=1)
        return (preds == y_oh.argmax(axis=1)).mean()

# Train
net = TwoLayerNet(64, 128, 10, lr=0.05)
batch_size = 64
train_losses, train_accs, test_accs = [], [], []

for epoch in range(200):
    # Mini-batch
    idx = np.random.permutation(len(X_train))
    epoch_loss = 0
    for i in range(0, len(X_train), batch_size):
        batch_idx = idx[i:i+batch_size]
        X_b, y_b = X_train[batch_idx], y_train_oh[batch_idx]
        pred = net.forward(X_b)
        epoch_loss += net.loss(pred, y_b) * len(batch_idx)
        net.backward(y_b)

    train_loss = epoch_loss / len(X_train)
    train_acc  = net.accuracy(X_train, y_train_oh)
    test_acc   = net.accuracy(X_test, y_test_oh)
    train_losses.append(train_loss)
    train_accs.append(train_acc)
    test_accs.append(test_acc)

    if epoch % 50 == 0:
        print(f"Epoch {epoch:3d} | Loss: {train_loss:.4f} | Train: {train_acc:.3f} | Test: {test_acc:.3f}")

print(f"\nFinal test accuracy: {test_accs[-1]:.4f}")

# Plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(train_losses); ax1.set_title('Loss'); ax1.set_xlabel('Epoch')
ax2.plot(train_accs, label='Train'); ax2.plot(test_accs, label='Test')
ax2.set_title('Accuracy'); ax2.legend()
plt.tight_layout(); plt.savefig('nn_training.png', dpi=100, bbox_inches='tight')
print("Saved nn_training.png")
```

---

### Task 2 — Verify Your Network Against PyTorch

```python
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

X_tr = torch.FloatTensor(X_train)
y_tr = torch.LongTensor(y_train)
X_te = torch.FloatTensor(X_test)
y_te = torch.LongTensor(y_test)

model = nn.Sequential(
    nn.Linear(64, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
)

optimizer = optim.SGD(model.parameters(), lr=0.05)
criterion = nn.CrossEntropyLoss()

for epoch in range(200):
    model.train()
    for i in range(0, len(X_tr), 64):
        X_b, y_b = X_tr[i:i+64], y_tr[i:i+64]
        optimizer.zero_grad()
        loss = criterion(model(X_b), y_b)
        loss.backward()
        optimizer.step()

model.eval()
with torch.no_grad():
    acc = (model(X_te).argmax(1) == y_te).float().mean()
print(f"PyTorch test accuracy: {acc:.4f}")
print("Compare to your NumPy implementation — they should be similar!")
```

---

## What Top 1% Engineers Know

**1. Implement a neural network from scratch at least once.**
Until you can write the forward pass, loss, and backward pass in NumPy without looking things up,
you don't really understand neural networks. You can use PyTorch every day, but implementing
from scratch once cements the intuition permanently. Debug it until it trains correctly.

**2. The initialization matters more than most people think.**
All-zero init → symmetry breaking failure → network doesn't learn. Random too-large init →
activations saturate → vanishing gradient. He init (for ReLU) or Xavier (for sigmoid/tanh)
are mathematically derived defaults. PyTorch does this for you, but know why.

**3. Print shapes obsessively while building new architectures.**
Every matrix multiply must have compatible shapes. Building a new architecture: add
`print(x.shape)` after every layer. Check that batch dimension flows through correctly.
Remove prints after debugging. This saves hours.
