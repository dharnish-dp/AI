# 6.4 — Reading a Trained Model's Coefficients

**One-sentence idea:** once a linear or logistic model is trained, its weights are not just numbers to plug into a formula — they're a readable explanation of what the model learned.

**Builds on:** [6.3 — Logistic Regression](03-logistic-regression.md)

## The picture

```
   Linear regression weight                Logistic regression weight
   ──────────────────────────               ────────────────────────────
   w = 45000 on `bedrooms`                  w = 2.0 on `late_payments`
        │                                        │
        ▼                                        ▼
   "+1 bedroom adds                         first convert: odds_ratio = eʷ = e² ≈ 7.4
    $45,000 to the price"                        │
    (read directly, no conversion)                ▼
                                             "+1 late payment multiplies
                                              the ODDS of default by ~7.4×"
```

## The everyday version

This is the real payoff of choosing a model this simple: unlike more complex models later in this course, you can look directly at the learned weights and explain every prediction in plain language, feature by feature.

## Reading linear regression coefficients — straightforward

Thanks to [6.1](01-what-a-weight-is.md): the weight *is* the effect size, in the target's own units.

- weight `45000` on `bedrooms` → "one more bedroom, all else equal, adds $45,000 to the predicted price."

## Reading logistic regression coefficients — one extra step

Logistic regression's weights act on `z` (the score *before* the sigmoid squashes it), not on the final probability directly. So a weight doesn't translate to "adds this many percentage points" — it translates to something called **log-odds**.

## From words to math

Convert log-odds into something readable — the **odds ratio**:

```
odds ratio  =  e^(weight)

weight = 2.0   →   odds ratio = e² ≈ 7.4
```

| weight | odds ratio | meaning |
|---|---|---|
| `> 0` | `> 1.0` | pushes the odds of class 1 **up** |
| `= 0` | `= 1.0` | no effect — odds unchanged |
| `< 0` | `< 1.0` | pushes the odds of class 1 **down** |

"Odds" itself is `p / (1-p)` — e.g. `p = 0.8` → odds `= 0.8/0.2 = 4`, read as "4 to 1." An odds ratio of 7.4 means: each one-unit increase in this feature **multiplies the odds** of class 1 by about 7.4× — not the probability directly, the odds.

## The one trap that wrecks this interpretation

Comparing raw weight *sizes* across features only means something if every feature is on a comparable scale — recall [4.2](../04-probability-and-statistics/02-mean-and-variance.md)'s point about wildly different variances.

```
weight = 0.0003  on annual_income   (ranges 20,000 – 500,000)
weight = 1.9     on a 0-to-1 feature

  Raw weight sizes suggest income barely matters. WRONG —
  income's tiny weight is multiplied by huge raw values;
  the true effect only becomes visible after scaling both
  features to comparable variance first.
```

Once scaled, weight size and true importance line up — which is why "always scale before interpreting coefficients" is a rule, not a suggestion.

**Check yourself:** A scaled logistic regression model has weight `-1.5` on a feature called `late_payments`. Is the odds ratio above or below 1, and does this feature push the prediction toward class 1 or away from it?

**Next:** Module 6 complete. Continue to Module 7 — Trees and Forests (see [00-course-map.md](../00-course-map.md); not yet rewritten in this format).
