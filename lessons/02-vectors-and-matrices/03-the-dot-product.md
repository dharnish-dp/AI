# 2.3 — The Dot Product

**One-sentence idea:** the dot product multiplies two vectors piece by piece and adds up the results — it's how a model turns a list of features into a single number.

**Builds on:** [2.2 — What Is a Matrix](02-what-is-a-matrix.md)

## The picture

```
   scores   [ 8.0,   7.5,   9.0 ]
                │      │      │
              × 0.5  × 0.2  × 0.3     ← multiply matching positions
   weights  [ 0.5,   0.2,   0.3 ]
                │      │      │
                ▼      ▼      ▼
              4.0 +  1.5  +  2.7   =   8.2   ← add them all up
                                          │
                                     the dot product
```

## The everyday version

- Imagine judging a diving competition. Five judges each give a score, and each judge's score is weighted differently (the head judge counts more than a trainee judge).
- The final score is: multiply each judge's score by their weight, then add all of those up.
- That is exactly what a dot product does — take a vector of values (the scores) and a vector of weights (how much each value counts), multiply matching pairs, and sum.

## Where this shows up in a model

Recall from [1.2](../01-ml-mindset/02-what-is-a-model.md) that a weight is "a number saying how much one input matters." A model's prediction is often nothing more than a dot product between a house's features and the model's learned weights:

```python
features = [1500, 3, 15]        # sqft, bedrooms, age
weights  = [200, 45000, -1000]  # how much each one matters

prediction = 1500*200 + 3*45000 + 15*(-1000)   # = 435,000
```

Every feature casts a "vote" equal to its value, scaled by how much the model has learned to trust it, and the votes get summed into one prediction. That's the entire computation.

## From words to math

For two vectors `a ∈ ℝⁿ` and `b ∈ ℝⁿ` (same length!):

```
a · b   =   Σᵢ aᵢbᵢ   =   a₁b₁ + a₂b₂ + ... + aₙbₙ
```

Read `Σ` (capital sigma) as "add up the following term, once for every value of the index below it" — it's just shorthand for the `+`-chain on the right, exactly what the diagram above walked through by hand.

A linear model's prediction is usually written `ŷ = w · x + b` — weights dot features, plus one extra number (the **bias**, `b`) that isn't multiplied by anything; it just shifts every prediction up or down by a constant, the same job the "12,000" did in [1.2](../01-ml-mindset/02-what-is-a-model.md)'s house-price example.

> ⚠️ **Shape rule:** the dot product only works when both vectors have the same dimension `n` — every entry needs a matching partner to multiply against. You can't dot a 3-number vector with a 5-number one.

**Check yourself:** If a weight is `0`, what does that say about how much the model trusts that feature? If a weight is negative, what does that say?

**Next:** [2.4 — Matrix Multiplication](04-matrix-multiplication.md)
