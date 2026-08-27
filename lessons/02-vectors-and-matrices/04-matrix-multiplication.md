# 2.4 — Matrix Multiplication

**One-sentence idea:** matrix multiplication is just doing the same dot product many times at once — one dot product per row.

**Builds on:** [2.3 — The Dot Product](03-the-dot-product.md)

## The picture

```
   houses (3 rows)         weights            predictions
  ┌──────────────┐        ┌──────┐            ┌────────┐
  │ 1500  3   15 │        │ 200  │            │ 435000 │  ← dot(row1, weights)
  │ 1800  4   10 │   @    │45000 │     =      │ 632000 │  ← dot(row2, weights)
  │  900  2   30 │        │-1000 │            │ 115000 │  ← dot(row3, weights)
  └──────────────┘        └──────┘            └────────┘
     (3 × 3)                (3,)                 (3,)

           same arithmetic as lesson 2.3 — just applied to every row at once
```

## The everyday version

- Go back to the diving competition, but now imagine 1,000 different divers, each with their own five scores, all judged by the same fixed judge weights.
- You don't want to compute "score × weight, summed" 1,000 separate times by hand.
- You want to hand the whole table of divers to a machine and get all 1,000 final scores back at once.

That's what matrix multiplication is: take a table of many vectors (a matrix) and one weight vector, and compute the dot product for every row, all in a single step.

```python
import numpy as np

houses  = np.array([[1500, 3, 15],     # house 1
                     [1800, 4, 10],     # house 2
                     [900,  2, 30]])    # house 3
weights = np.array([200, 45000, -1000])

predictions = houses @ weights   # one dot product per row, all at once
print(predictions)               # [ 435000.  632000.  115000.]
```

A model rarely predicts for one example at a time in practice — it predicts for a whole batch of examples together, because doing 1,000 dot products one-by-one in a loop is far slower than doing them all at once this way. Every "forward pass" you'll hear about later in this course is built from exactly this operation, repeated.

## From words to math

| Plain English | Symbol |
|---|---|
| batch prediction: matrix of examples, times weight vector | `ŷ = Xw`, where `X ∈ ℝ^(m×n)`, `w ∈ ℝⁿ`, giving `ŷ ∈ ℝᵐ` — one prediction per row |
| general matrix multiply | `A ∈ ℝ^(m×k)` times `B ∈ ℝ^(k×n)` gives `C ∈ ℝ^(m×n)` |
| one entry of the result | `Cᵢⱼ = Σₖ AᵢₖBₖⱼ` — row `i` of `A`, dotted with column `j` of `B` |

The rule to memorize is the **shape check**: the *inner* dimensions must match (`A`'s columns = `B`'s rows, both `k`), and the *outer* dimensions (`m` and `n`) survive into the result:

```
(m × k)  @  (k × n)  =  (m × n)
       ▲       ▲
       └───┬───┘
      must match
```

This is exactly why `houses @ weights` worked above: `houses` is `(3, 3)`, `weights` is `(3,)` — treated as `(3, 1)` — inner dimensions both `3`, so it's valid and produces `(3,)` predictions.

**Check yourself:** If you have a matrix of 500 houses (each with 3 features) and a weight vector of 3 numbers, how many predictions come out the other end?

**Next:** [2.5 — Why ML Uses Matrices](05-why-ml-uses-matrices.md)
