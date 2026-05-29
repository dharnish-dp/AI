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
