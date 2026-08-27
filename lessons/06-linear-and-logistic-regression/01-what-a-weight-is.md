# 6.1 — What a Weight Is

**One-sentence idea:** a weight is a number that says how much one feature pushes the prediction up or down, per unit of that feature.

**Builds on:** [5.3 — Overfitting vs. Underfitting](../05-how-machines-learn/03-overfitting-vs-underfitting.md)

## The picture

```
   feature        value      weight        contribution
   ────────────────────────────────────────────────────
   sqft            1500    ×  200      =    300,000
   bedrooms           3    ×  45000    =    135,000
   age                15   ×  -1000    =     -15,000
                                          ───────────
                                bias  +      12,000
                                          ───────────
                              prediction =  432,000

   bigger |weight|  → stronger push, per unit
   positive weight  → pushes prediction UP as feature grows
   negative weight  → pushes prediction DOWN as feature grows
```

## The everyday version

- Think of a real-estate agent's rule of thumb: "around here, every extra 100 sqft adds about $20,000 to a house's price, and every extra bedroom adds about $45,000."
- Those two numbers are exactly what a weight is: a fixed rate of "how much this one property is worth, per unit of it."
- A weight always ties to one specific feature and answers one question: *if I increase this feature by one unit, holding everything else fixed, how much does the prediction change?*

```
prediction ≈ 200×sqft + 45000×bedrooms + (-1000)×age + 12000
```

The "12000" isn't attached to any feature — it's the **bias** (or intercept): the predicted price when every feature is zero. It shifts every prediction up or down by the same constant amount.

## Sign and size both carry meaning

- **Sign:** positive weight → feature pushes the prediction up as it grows. Negative → pushes it down.
- **Size:** a weight of 45,000 matters far more per unit than a weight of 200, even though both are positive.

This is the same "weight" first introduced conceptually in [1.2](../01-ml-mindset/02-what-is-a-model.md) and computed mechanically as part of a dot product in [2.3](../02-vectors-and-matrices/03-the-dot-product.md) — the next two lessons are about how a model actually *finds* the right numbers for these weights, rather than a human guessing them.

## From words to math

The house-price line above, written formally:

```
   ŷ  =  w₁x₁  +  w₂x₂  +  w₃x₃  +  b        (spelled out, one term per feature)

   ŷ  =  w · x  +  b                          (compact — the dot product from 2.3)
```

`w = [w₁, w₂, w₃]` is the weight vector, `x = [x₁, x₂, x₃]` is one example's feature vector, `b` is the bias. This is exactly the `ŷ = f(x; θ)` shape from [1.2](../01-ml-mindset/02-what-is-a-model.md), where `θ` bundles `w` and `b` together as "everything trainable."

**Check yourself:** If a model's weight on `bedrooms` is `45000` and its weight on `garage_spaces` is `9000`, which feature does the model think matters more per unit, and by how much?

**Next:** [6.2 — Linear Regression](02-linear-regression.md)
