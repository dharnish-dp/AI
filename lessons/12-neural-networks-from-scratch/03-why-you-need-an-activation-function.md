# 12.3 — Why You Need an Activation Function

**One-sentence idea:** stacking layers of plain dot products collapses back into one single dot product, so a network needs a non-linear "bend" between layers to actually gain any new power from depth.

**Builds on:** [12.2 — Stacking Neurons Into Layers](02-stacking-neurons-into-layers.md)

## The picture

```
   WITHOUT a bend between layers:

   x ──▶ [W₁·x + b₁] ──▶ [W₂·(...) + b₂] ──▶ ŷ
                                                 ...algebraically collapses to...
   x ──▶ [        one big W·x + b        ] ──▶ ŷ      ← no more powerful than ONE layer


   WITH a bend (activation) between layers:

   x ──▶ [W₁·x + b₁] ──▶ bend ──▶ [W₂·(...) + b₂] ──▶ ŷ
                            ▲
                     this is what makes stacking actually add power —
                     the bend can't be un-done by any later matrix multiply
```

## The everyday version

- Imagine a photocopier that only ever scales and shifts an image — never bends or warps it. Feed a straight line into a chain of ten such photocopiers and you still get a straight line out. No number of "scale and shift" steps ever produces a curve.
- Two straight lines chained together are still one straight line, described by different numbers. Matrix multiplies (plus bias) are exactly this: "scale and shift," nothing else — this is what a linear layer does, layer after layer.
- To get an actual curve or a corner into what the network can represent, you need one step in the chain that genuinely bends things — something that isn't itself another straight line. That bend is called an **activation function**.

## Proving the collapse, with real numbers

- Take two tiny one-neuron "layers," each just a single number multiplying its input, no bias, purely to see the collapse clearly.
- Layer 1: `h = 3x`. Layer 2: `y = 2h`. Chain them: `y = 2(3x) = 6x`.
- That's identical to a single layer with weight `6`. No amount of chaining more layers like this (`y = 2(3(5(4x)))`, etc.) ever produces anything other than "some single number times `x`" — a straight line through the origin.
- The general version, with full matrices and biases, works the same way: `W₂·(W₁·x + b₁) + b₂` expands to `(W₂W₁)·x + (W₂b₁ + b₂)` — one matrix, one bias, one linear layer, no matter how many layers you started with.
- This is why "depth" is worthless without something that breaks the pattern between layers.

## The fix: bend the output before passing it on

- After computing a layer's `z = W·x + b`, apply a non-linear function to every entry of `z` *before* handing it to the next layer. That non-linear function is the **activation function**, and its output is called the **activation**, `a = activation(z)`.
- Two common choices:

```
   ReLU(z) = max(0, z)              sigmoid(z) = 1 / (1 + e⁻ᶻ)

   z < 0  →  0   (blocked)          squashes any z into (0, 1)
   z ≥ 0  →  z   (passed through)   — the exact curve from
                                       6.3 — Logistic Regression
   a simple, cheap "hinge" bend       a smooth "squashing" bend
```

- Sigmoid is the same curve already introduced in [6.3 — Logistic Regression](../06-linear-and-logistic-regression/03-logistic-regression.md), where it turned a raw score into a probability. Inside a network, it can play the same bending role between hidden layers, though ReLU is more common there in practice because it's cheaper to compute and avoids a problem covered later in this course.
- Either way, the moment you insert one of these between two linear layers, `W₂·activation(W₁·x + b₁) + b₂` can **not** be simplified back down into a single `W·x + b`. The bend survives — that's precisely the extra power depth buys you: the ability to represent curved, multi-piece decision boundaries that no single straight line or hyperplane can.

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| a layer's raw output (Lesson 12.2) | `z = W·x + b` | still purely linear in `x` |
| the activation function | `a = f(z)` | applied entrywise to every neuron's `z` |
| ReLU | `f(z) = max(0, z)` | zero below 0, identity above 0 |
| sigmoid | `f(z) = 1/(1+e⁻ᶻ)` | squashes to `(0, 1)`, same as [6.3](../06-linear-and-logistic-regression/03-logistic-regression.md) |
| why it matters | `W₂f(W₁x+b₁)+b₂ ≠ Wx+b` for any single `W, b` | the collapse from the section above no longer applies |

**Check yourself:** Two linear layers are chained with no activation in between: `h = 2x + 1`, then `y = 5h - 3`. Write `y` as a single `w·x + b` and explain in one sentence why an activation function would prevent that collapse.

**Next:** [12.4 — The Forward Pass, Step by Step](04-the-forward-pass-step-by-step.md)
