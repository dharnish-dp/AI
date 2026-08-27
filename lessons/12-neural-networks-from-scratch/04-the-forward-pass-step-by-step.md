# 12.4 — The Forward Pass, Step by Step

**One-sentence idea:** running a whole neural network on one input is nothing but matrix-multiply, activation, matrix-multiply, activation — the same two operations, chained, with real numbers all the way through.

**Builds on:** [12.3 — Why You Need an Activation Function](03-why-you-need-an-activation-function.md)

## The picture

```
   x (2 inputs)
     │
     ▼
   ┌─────────────────────┐
   │  z1 = W1·x + b1     │   matrix multiply (Lesson 12.2) — hidden layer, 2 neurons
   └─────────────────────┘
     │
     ▼
   ┌─────────────────────┐
   │  a1 = ReLU(z1)      │   activation (Lesson 12.3) — bends the output
   └─────────────────────┘
     │
     ▼
   ┌─────────────────────┐
   │  z2 = W2·a1 + b2    │   matrix multiply again — output layer, 1 neuron
   └─────────────────────┘
     │
     ▼
   ┌─────────────────────┐
   │  ŷ = σ(z2)          │   activation again — squashes to a probability (6.3)
   └─────────────────────┘
     │
     ▼
    output

   this whole chain — matmul → activation → matmul → activation — is called
   "the forward pass": running an input through the network to get a prediction
```

## The everyday version

- This is exactly the assembly line the last three lessons built, piece by piece — nothing here is new machinery, only the act of running the pieces one after another.
- [12.1](01-what-a-single-neuron-computes.md) gave you one neuron's arithmetic. [12.2](02-stacking-neurons-into-layers.md) showed a whole layer of neurons is one matrix multiply. [12.3](03-why-you-need-an-activation-function.md) showed why you must bend the result before the next layer. The "forward pass" is simply: do that, then do it again, as many times as there are layers.
- Every framework you'll ever use (scikit-learn's `MLPClassifier`, PyTorch, TensorFlow) runs precisely this sequence internally when you call `.predict(x)` or `model(x)`. Nothing is hidden — it's the arithmetic below, done for you, fast.

## Worked example, by hand

Network: 2 inputs → hidden layer of 2 neurons (ReLU) → 1 output neuron (sigmoid). One example, `x = [2, 3]`.

```
Chosen weights (small and fixed, so every step is checkable):

  W1 = [[ 0.5, -0.5],       b1 = [ 0.2, -0.1]      (hidden layer: 2 in → 2 out)
        [ 0.3,  0.8]]

  W2 = [ 0.6, -0.4]         b2 = 0.5                (output layer: 2 in → 1 out)
```

**Step 1 — hidden layer, matrix multiply** (row `j` of `W1` is hidden neuron `j`'s weight vector, from [12.2](02-stacking-neurons-into-layers.md)):

```
  z1[0] = 0.5×2 + (-0.5)×3 + 0.2  =  1.0 - 1.5 + 0.2  =  -0.3
  z1[1] = 0.3×2 +   0.8×3 + (-0.1) =  0.6 + 2.4 - 0.1  =   2.9

  z1 = [-0.3, 2.9]
```

**Step 2 — hidden layer, activation** (ReLU from [12.3](03-why-you-need-an-activation-function.md), applied entrywise):

```
  a1[0] = ReLU(-0.3) = max(0, -0.3) = 0.0     ← this neuron is off for this input
  a1[1] = ReLU( 2.9) = max(0,  2.9) = 2.9

  a1 = [0.0, 2.9]
```

**Step 3 — output layer, matrix multiply** (one neuron now, so it's one dot product — [12.1](01-what-a-single-neuron-computes.md)):

```
  z2 = 0.6×0.0 + (-0.4)×2.9 + 0.5
     = 0.0 - 1.16 + 0.5
     = -0.66
```

**Step 4 — output layer, activation** (sigmoid, the exact curve from [6.3 — Logistic Regression](../06-linear-and-logistic-regression/03-logistic-regression.md)):

```
  ŷ = σ(-0.66) = 1 / (1 + e^0.66) = 1 / (1 + 1.9348) = 1 / 2.9348 ≈ 0.341
```

The network's final prediction for `x = [2, 3]` is `ŷ ≈ 0.341` — a probability, because the last activation was sigmoid. Every number above was produced by exactly two operations, repeated: a matrix multiply, then an activation, then a matrix multiply, then an activation.

```python
import numpy as np

x  = np.array([2, 3])
W1 = np.array([[0.5, -0.5], [0.3, 0.8]]);  b1 = np.array([0.2, -0.1])
W2 = np.array([0.6, -0.4]);                b2 = 0.5

z1 = W1 @ x + b1
a1 = np.maximum(0, z1)                 # ReLU
z2 = W2 @ a1 + b2
y_hat = 1 / (1 + np.exp(-z2))          # sigmoid

print(a1, z2, y_hat)   # [0.  2.9]  -0.66  0.3407...
```

## From words to math

| Plain English | Symbol | Where it came from |
|---|---|---|
| hidden layer's raw output | `z1 = W1·x + b1` | matrix multiply, [12.2](02-stacking-neurons-into-layers.md) |
| hidden layer's bent output | `a1 = ReLU(z1)` | activation, [12.3](03-why-you-need-an-activation-function.md) |
| output layer's raw output | `z2 = W2·a1 + b2` | matrix multiply again — note the input is `a1`, not `x` |
| final prediction | `ŷ = σ(z2)` | sigmoid, [6.3](../06-linear-and-logistic-regression/03-logistic-regression.md) |

The pattern generalizes to any number of layers: each layer takes the *previous* layer's activation as its input, does its own `W·(...) + b`, then bends the result — until the last layer, whose output is the network's prediction.

**Check yourself:** In the worked example, hidden neuron 0 output exactly `0.0` after ReLU. If you only changed `x` to `[5, 5]` (keeping all weights the same), would that neuron still be off? Compute its new `z1[0]` to check.

**Next:** Module 12 complete. Continue to Module 13 — Backpropagation (see [00-course-map.md](../00-course-map.md); not yet rewritten in this format).
