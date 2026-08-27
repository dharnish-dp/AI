# 6.2 — Linear Regression

**One-sentence idea:** linear regression is the search for the one straight line (or flat hyperplane, with more features) that fits your data as closely as possible, measured by squared error.

**Builds on:** [6.1 — What a Weight Is](01-what-a-weight-is.md)

## The picture

```
   price
     │           x
     │       x       x
     │   x  ╱────────────  ← the ONE line that stays
     │    ╱x    x            closest, on average, to
     │  ╱  x                 every point (least squared
     │╱  x                   error)
     └──────────────────▶ sqft
```

## The everyday version

- Plot sqft on one axis and price on the other for 500 houses. The points form a rough upward trend, but no single straight line passes through all of them exactly — there's noise.
- Linear regression draws the *one* line through that scatter that stays, on average, as close as possible to every point — using squared error, from [4.4](../04-probability-and-statistics/04-what-a-loss-function-measures.md), as the definition of "close."
- This is exactly the training loop from [5.1](../05-how-machines-learn/01-what-training-actually-does.md): start with random weights, measure squared-error loss, compute the gradient, nudge downhill, repeat — except for this one model shape (`ŷ = w·x + b`), there's a shortcut.

## The shortcut: an exact answer, no repeating required

Because the squared-error loss for a straight line has one single lowest point — no false valleys to get stuck in — you can skip the "nudge repeatedly" part of gradient descent entirely and jump straight to the bottom using algebra. This shortcut, the **normal equation**, is what most libraries actually use for plain linear regression instead of running gradient descent at all.

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)          # solves for w, b directly — no training loop
predictions = model.predict(X_test)
print(model.coef_, model.intercept_)  # the learned w and b
```

## From words to math

Fold the bias into `X` as an extra constant column (a common trick, so `w` alone captures both). The loss, in matrix form:

```
L(w)  =  (1/n) ‖y - Xw‖²
```

Setting its gradient to zero — the same "flat ground means you've found the minimum" idea from [3.1](../03-rate-of-change-and-gradients/01-what-a-derivative-means.md), applied to every weight at once — and solving algebraically gives the **normal equation**:

```
w*  =  (XᵀX)⁻¹ Xᵀy
```

| Piece | What it needs to be true |
|---|---|
| `(XᵀX)⁻¹` exists | no feature is an exact combination of the others (no perfect duplicate or sum-of-other-features column) |

When that condition fails, the matrix can't be inverted and the shortcut breaks — this is why real pipelines drop redundant columns before fitting. For large datasets or more complex models later in this course, computing `(XᵀX)⁻¹` becomes too slow, and gradient descent — the general-purpose method from Module 5 — takes over instead.

**Check yourself:** Why does linear regression get to skip the "repeat thousands of times" part of training that Module 5 described as universal, while most other models can't?

**Next:** [6.3 — Logistic Regression](03-logistic-regression.md)
