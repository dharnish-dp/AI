# 4.2 — Mean and Variance

**One-sentence idea:** the mean tells you where data centers, and the variance tells you how spread out it is around that center.

**Builds on:** [4.1 — What Probability Measures](01-what-probability-measures.md)

## The picture

```
   Class A (low variance)              Class B (high variance)
   same mean = 75                      same mean = 70

        ▁▂▅█▅▂▁                        █▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁█
   ─────┼────────▶                ─────┼────────────────▶
        75                             70
   tightly clustered                   scattered far from center
   around the mean                     even though the mean looks similar
```

## The everyday version

- Imagine two classes took the same test, and both averaged 75%. Sounds identical — until you learn that in Class A, everyone scored between 70% and 80%, while in Class B, half the students scored 40% and the other half scored 100%.
- Same average, wildly different spread.
- **Mean** is that average — add everything up, divide by the count. It answers "where's the center?"
- **Variance** answers the second question: "how far does the data typically stray from that center?" Small variance → most values sit close to the mean. Large variance → values are scattered far from it.

```
scores_A = [70, 72, 78, 80]   mean = 75,  low variance (tightly clustered)
scores_B = [40, 40, 100, 100] mean = 70,  high variance (spread far apart)
```

## Why this matters for ML

Features on wildly different scales (e.g. "house price" in the hundreds of thousands vs. "number of bedrooms" in single digits) can confuse a model, because a huge-variance feature can dominate the arithmetic just by being numerically bigger — not because it's more important. A common fix, which later lessons will build on, is to rescale every feature to have a comparable mean and variance before training.

## From words to math

```
        1                                    1
μ  =  ─── Σᵢ xᵢ                σ²  =       ─── Σᵢ (xᵢ - μ)²
        n                                    n
  "add up all n values,           "for every value, measure its
   divide by how many              distance from the mean, SQUARE
   there are" — the                that distance, then average
   ordinary average"               the squared distances"
```

Squaring in the `σ²` formula does two jobs at once: it makes far-below and far-above both count as "far" (no cancellation), and it punishes big misses harder than small ones — the next two lessons reuse this exact "squared distance" shape for two different purposes.

`σ` on its own (without the square, called the **standard deviation**) undoes that squaring, bringing the spread back into the data's original units — it's why you'll see both `σ` and `σ²` used, depending on whether the units need to match the data or not.

**Check yourself:** Two features have the same mean but one has ten times the variance of the other. Which one is more spread out around its average?

**Next:** [4.3 — Distributions](03-distributions.md)
