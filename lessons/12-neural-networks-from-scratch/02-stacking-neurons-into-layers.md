# 12.2 — Stacking Neurons Into Layers

**One-sentence idea:** a layer is just many neurons computed side by side on the same input, and computing all of them at once is exactly the matrix multiplication you already know.

**Builds on:** [12.1 — What a Single Neuron Computes](01-what-a-single-neuron-computes.md)

## The picture

```
   same input, x = [x₁, x₂]              three separate neurons, three separate weight vectors

   x₁ ──┬──w₁ᵃ──┐
        │       ├──▶ Σ + b_a ──▶ z_a     neuron a:  z_a = w_a·x + b_a
        └──w₁ᵃ──┘
   x₂ ──┴──w₂ᵃ──┘

   x₁ ──┬──w₁ᵇ──┐
        │       ├──▶ Σ + b_b ──▶ z_b     neuron b:  z_b = w_b·x + b_b
        └──w₂ᵇ──┘
   x₂ ──┴────────┘

   x₁ ──┬──w₁ᶜ──┐
        │       ├──▶ Σ + b_c ──▶ z_c     neuron c:  z_c = w_c·x + b_c
        └──w₂ᶜ──┘
   x₂ ──┴────────┘

   stack z_a, z_b, z_c into one vector  →  z = [z_a, z_b, z_c]   ← "the layer's output"
```

## The everyday version

- Recall the diving-competition matrix multiply from [2.4](../02-vectors-and-matrices/04-matrix-multiplication.md): many divers (rows), one fixed judge weight vector, one score per diver — computed all at once instead of one dot product at a time.
- A layer flips that picture around: now it's **one** input (one "diver"), but **many different judges**, each with their own weight vector, each producing their own score from the same input.
- Three neurons in a layer means three separate weight vectors and three separate biases, each doing its own `w · x + b` from [12.1](01-what-a-single-neuron-computes.md) — but all reading the *same* `x`.
- Stack those three weight vectors as the *rows* of a matrix `W`, and stack the three biases into a vector `b`. Now computing all three neurons at once is a single matrix multiply, exactly the shape-check rule from [2.4](../02-vectors-and-matrices/04-matrix-multiplication.md).

```python
import numpy as np

x = np.array([1500, 3])                     # one house: [sqft, bedrooms]

W = np.array([[200,   45000],                # neuron a's weights
              [ -50,  10000],                # neuron b's weights
              [ 300,  -5000]])               # neuron c's weights
b = np.array([12000, 500, -8000])            # one bias per neuron

z = W @ x + b     # THREE dot products, computed together
print(z)          # [447000.  15500.  429000.]
```

- This is why the word "layer" makes sense: three neurons, drawn side by side, each independently looking at the same input — a layer is a *width*, not a sequence.
- A network is built from these layers chained one after another — that chaining is the subject of [12.4](04-the-forward-pass-step-by-step.md), after one more missing piece.

## From words to math

| Plain English | Symbol | Shape |
|---|---|---|
| one input example | `x` | `(n_in,)` — one entry per feature |
| all neurons' weights, one row each | `W` | `(n_out, n_in)` — `n_out` neurons, each with `n_in` weights |
| all neurons' biases | `b` | `(n_out,)` — one bias per neuron |
| the whole layer's output | `z = W·x + b`, componentwise `zⱼ = wⱼ·x + bⱼ` | `(n_out,)` — one pre-activation per neuron |

The shape check from [2.4](../02-vectors-and-matrices/04-matrix-multiplication.md) confirms this is valid: `W` is `(n_out × n_in)`, `x` is `(n_in × 1)`, inner dimensions both `n_in` — match — giving a `(n_out × 1)` result, one number per neuron.

In practice you rarely pass one input at a time either — a whole batch of examples `X` (shape `(batch, n_in)`) is multiplied by `Wᵗ` at once, giving `Z` of shape `(batch, n_out)`: every neuron's output, for every example, in one matrix multiply.

**Check yourself:** A layer has 4 neurons and takes an input vector of length 5. What are the shapes of `W` and `b`, and what is the shape of the layer's output `z`?

**Next:** [12.3 — Why You Need an Activation Function](03-why-you-need-an-activation-function.md)
