# 12.1 — What a Single Neuron Computes

**One-sentence idea:** a single neuron does nothing new — it's a dot product of inputs and weights, plus a bias, exactly like the models you already know.

**Builds on:** [11 — Feature Engineering](../11-feature-engineering/04-creating-new-features.md)

## The picture

```
   inputs         weights
   x₁ ──────w₁──────┐
                     ├──▶  Σ (w·x)  ──▶  + b  ──▶  z
   x₂ ──────w₂──────┘

   x₁ = 1500 (sqft)     w₁ = 200
   x₂ = 3    (bedrooms)  w₂ = 45000
   b  = 12000

   z = (1500 × 200) + (3 × 45000) + 12000
     = 300000 + 135000 + 12000
     = 447000

   "one neuron" = one dot product + one bias = one number out (z)
```

## The everyday version

- You already met this exact computation as a house-price model in [6.1 — What a Weight Is](../06-linear-and-logistic-regression/01-what-a-weight-is.md): multiply each feature by its weight, add them up, add a bias.
- A "neuron" is just a new name for that same recipe, borrowed from biology because early researchers thought it loosely resembled how a brain cell fires. The name stuck; the resemblance is not the point — the math is.
- Nothing about calling it a "neuron" changes what it computes. If you can compute `w · x + b`, you can compute what a neuron computes. That's the whole lesson.
- The only genuinely new vocabulary: the raw output of that dot-product-plus-bias is usually called `z`, the neuron's **pre-activation**. (Why it needs a special name — and what happens to it next — is [12.3](03-why-you-need-an-activation-function.md). For now, `z` is the final answer.)

## Where the pieces come from

- `x` — the feature vector for one example. Built by hand or engineered, as in [11 — Feature Engineering](../11-feature-engineering/04-creating-new-features.md).
- `w` — one weight per feature, same role as in [6.1](../06-linear-and-logistic-regression/01-what-a-weight-is.md): how strongly, and in which direction, that feature pushes the output.
- `b` — the bias, same role as always: a constant shift, independent of any feature.
- `w · x` — the dot product, defined mechanically in [2.3 — The Dot Product](../02-vectors-and-matrices/03-the-dot-product.md): multiply matching entries, add up the results.

A single neuron is not a smaller or simpler version of linear regression — it *is* linear regression's formula, unchanged. The difference only shows up once you have many neurons and stack them, starting in the next two lessons.

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| one feature value | `xᵢ` | i-th entry of the input vector |
| its weight | `wᵢ` | how much `xᵢ` pushes the output, per unit |
| weighted sum of all features | `w · x = Σᵢ wᵢxᵢ` | the dot product from [2.3](../02-vectors-and-matrices/03-the-dot-product.md) |
| constant shift | `b` | the bias, same idea as [6.1](../06-linear-and-logistic-regression/01-what-a-weight-is.md) |
| the neuron's output | `z = w · x + b` | the pre-activation — one number, for one example |

```
z = w·x + b
```

That's it. No new arithmetic, no new symbol you haven't already used.

**Check yourself:** If a neuron has weights `w = [2, -1]` and bias `b = 3`, what is `z` for the input `x = [4, 5]`?

**Next:** [12.2 — Stacking Neurons Into Layers](02-stacking-neurons-into-layers.md)
