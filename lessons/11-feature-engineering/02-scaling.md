# 11.2 — Scaling

**One-sentence idea:** scaling rewrites every feature onto a comparable range so that no feature dominates a model's math simply for being measured in bigger units.

**Builds on:** [11.1 — What a Feature Is](01-what-a-feature-is.md)

## The picture

```
   BEFORE SCALING                          AFTER SCALING
   sqft:      900 ─── 2200                 sqft:      -1.4 ─── 1.5
   bedrooms:    2 ─── 5                    bedrooms:  -1.0 ─── 1.5

   sqft's raw numbers are ~500x           both features now live on
   bigger than bedrooms' — a model        the SAME footing: mean 0,
   can mistake "bigger numbers" for       spread 1. Neither wins by
   "matters more"                         being measured in bigger units
```

## The everyday version

- Imagine comparing two runners by "distance covered in meters" and "time taken in hours." The meter numbers (thousands) will swamp the hour numbers (single digits) in any calculation that adds or compares them directly — not because distance matters more, but because of the units chosen.
- Features have exactly this problem. "Square footage" naturally lands in the thousands; "number of bedrooms" naturally lands under ten. Nothing about the *world* says sqft is 500 times more important — it's just measured in smaller units per step.
- Scaling fixes this by putting every feature through the same conversion, so all of them end up centered around the same middle value with the same typical spread.

## Why this matters, mechanically

- [4.2 — Mean and Variance](../04-probability-and-statistics/02-mean-and-variance.md) already showed that a feature's spread (variance) is a real, measurable thing, not just an inconvenience.
- Gradient descent ([3.4](../03-rate-of-change-and-gradients/04-gradient-descent.md)) takes one step size across *all* weights at once. If one feature's raw values are huge and another's are tiny, the loss surface becomes a long, narrow bowl — steep in one direction, nearly flat in the other — and a single learning rate can't serve both directions well.
- [6.4 — Reading a Trained Model's Coefficients](../06-linear-and-logistic-regression/04-reading-a-trained-models-coefficients.md) already flagged the other half of this problem: comparing raw weight *sizes* to judge feature importance is meaningless unless every feature was scaled onto the same footing first. A weight of `0.0003` on income and `1.9` on a 0-to-1 feature does not mean income barely matters — it means income's values are just numerically enormous.
- Tree-based models (coming in Module 7) don't have this problem — they split on thresholds, not on raw magnitude — but every model that computes weighted sums or distances (linear regression, logistic regression, neural networks, k-nearest-neighbors) needs scaled features to behave sensibly.

## Standardization: the actual formula

The most common scaling method reuses [4.2](../04-probability-and-statistics/02-mean-and-variance.md)'s mean and standard deviation directly:

```
x'  =  (x - μ) / σ

  x   = one raw feature value
  μ   = that feature's mean, across all training examples
  σ   = that feature's standard deviation
  x'  = the scaled value: how many standard deviations x sits from the mean
```

Do this **per feature**, using only training-data statistics — reusing `μ` and `σ` computed on training data (never the test set) to scale test examples too, otherwise the test set's information leaks into training.

A worked example:

```
Raw column "sqft":   [1500, 1800, 2200, 900, 1200]
  μ = 1520,  σ ≈ 453.4

  x' = (x - 1520) / 453.4:
    1500 → -0.044
    1800 →  0.618
    2200 →  1.500
     900 → -1.368
    1200 → -0.706
```

Every scaled feature now has mean ≈ 0 and standard deviation ≈ 1 — regardless of whether the raw values were in the thousands or under ten, so no feature dominates just by having bigger raw numbers.

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| how far from average, in original units | `x - μ` | raw distance from the mean |
| how far from average, in "typical spreads" | `(x - μ) / σ` | the same distance, measured in units of standard deviation |
| result | `x'` | comparable across every feature, whatever its original units were |

**Check yourself:** Two features have raw ranges `[0, 1]` and `[10000, 50000]`. After standardizing both with `x' = (x - μ)/σ`, which one will have the larger typical spread — or will they end up comparable?

**Next:** [11.3 — Encoding Categories](03-encoding-categories.md)
