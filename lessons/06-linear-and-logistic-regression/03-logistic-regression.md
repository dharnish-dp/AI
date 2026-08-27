# 6.3 — Logistic Regression

**One-sentence idea:** logistic regression is linear regression's straight line, squeezed through a curve so its output always lands between 0 and 1 — a probability instead of an unbounded number.

**Builds on:** [6.2 — Linear Regression](02-linear-regression.md)

## The picture

```
   probability
     1 │                    ________________
       │                 ╱
   0.5 │             ╱      ← the sigmoid curve
       │         ╱
     0 │____╱
       └──────────┼──────────────────▶ z  (raw score = w·x + b)
                   0

   z very negative → p ≈ 0        z = 0 → p = 0.5        z very positive → p ≈ 1
```

## The everyday version

- Linear regression's `w·x + b` can output anything — 400,000, or -12, or 8 million. Fine for predicting price, useless for predicting "is this spam?", because a probability has to live strictly between 0 and 1.
- Logistic regression's one new idea: after computing the usual `w·x + b`, feed the result through a squashing function that maps any real number into `(0, 1)`.

```
raw score (z = w·x + b)     -10      -2      0      2      10
squashed probability        ~0.00   0.12   0.50   0.88   ~1.00
```

Everything you learned about weights in [6.1](01-what-a-weight-is.md) still applies to `z` — a bigger weight still means a stronger push — it's just that the push now moves a probability instead of a raw number, and a probability of `≥ 0.5` becomes the decision "class 1," otherwise "class 0."

## From words to math

**The squashing function — sigmoid:**

```
             1
σ(z)  =  ─────────
          1 + e⁻ᶻ
```

**The full model, in three steps:**

```
   z = w·x + b        (same linear combination as regression)
   p = σ(z)           (squash to a probability)
   ŷ = 1 if p ≥ 0.5, else 0     (decision threshold)
```

**The loss:** cross-entropy — the same formula from [4.4](../04-probability-and-statistics/04-what-a-loss-function-measures.md) — instead of squared error, because squared error assumes the kind of continuous, evenly-spread wrongness that doesn't fit a 0-or-1 label well.

- Cross-entropy isn't picked by taste. It's exactly the loss you get by asking "what weights make the labels I actually observed the most probable outcome?" (an idea called **maximum likelihood**) and working through the algebra.
- The short version: treat each label as a coin flip with probability `p`, and cross-entropy falls straight out of that assumption. (The full derivation is a story for a more advanced pass later in this course.)

**No shortcut here.** Unlike linear regression, `σ(z)` bends the loss surface just enough that setting the gradient to zero no longer has a clean algebraic solution. Logistic regression is always trained with the repeat-and-nudge loop from Module 5, never a one-shot formula.

```python
from sklearn.linear_model import LogisticRegression

clf = LogisticRegression()
clf.fit(X_train, y_train)
probabilities = clf.predict_proba(X_test)[:, 1]   # P(class = 1)
```

**Check yourself:** If `z = w·x + b = 0` exactly, what probability does the sigmoid output, and which class does the model predict?

**Next:** [6.4 — Reading a Trained Model's Coefficients](04-reading-a-trained-models-coefficients.md)
