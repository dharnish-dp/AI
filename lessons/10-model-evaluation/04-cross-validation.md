# 10.4 — Cross-Validation

**One-sentence idea:** one train/test split can be lucky or unlucky by chance, so testing the model on several different splits and averaging the results gives a far more trustworthy score.

**Builds on:** [10.3 — The Confusion Matrix](03-the-confusion-matrix.md)

## The picture

```
   ALL DATA split into 5 equal chunks:  [1][2][3][4][5]

   ROUND 1:  train on [2][3][4][5]   test on [1]   →  score 0.91
   ROUND 2:  train on [1][3][4][5]   test on [2]   →  score 0.93
   ROUND 3:  train on [1][2][4][5]   test on [3]   →  score 0.94
   ROUND 4:  train on [1][2][3][5]   test on [4]   →  score 0.92
   ROUND 5:  train on [1][2][3][4]   test on [5]   →  score 0.94

   every chunk gets to be the test set exactly once
                        │
                        ▼
        average = 0.928     spread = ±0.013
        (the real estimate)   (how much to trust it)
```

## The everyday version

- Imagine judging a chef with a single tasting. If that one plate happens to be their best dish, you'd rate them too highly; if it's an off night, too harshly. One sample is noisy.
- A single [train/test split](01-why-you-never-test-on-training-data.md) has the same problem: by pure chance, the 20% you set aside as the test set might be unusually easy or unusually hard. The score you get depends partly on the model, and partly on which rows happened to land in the test set.
- **K-fold cross-validation** fixes this by tasting several plates instead of one: split the data into `k` equal chunks (5 and 10 are common choices), and run the train/test procedure `k` times — each time using a different chunk as the test set and the rest as training.
- Every row gets used for testing exactly once and for training the rest of the time. You end up with `k` separate scores instead of one.
- Report the **average** of those scores as your best estimate of real performance, and the **spread** (how much the scores vary from fold to fold) as a measure of how much to trust that average. A tight spread (like ±0.01) means the model performs consistently regardless of which data it sees; a wide spread (like ±0.15) means the single-split number you might otherwise have reported could easily have been a lucky or unlucky fluke.

```python
from sklearn.model_selection import cross_val_score, KFold

cv = KFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=cv)

print(scores)                                   # one score per fold
print(f"{scores.mean():.3f} ± {scores.std():.3f}")   # the trustworthy summary
```

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| number of chunks the data is split into | `k` | commonly 5 or 10 |
| the score from testing on chunk `i` | `Lᵢ` | one number per fold, `i = 1..k` |
| the reliable performance estimate | `(1/k) Σ Lᵢ` | mean across all `k` folds |
| how much that estimate should be trusted | `std(L₁, ..., Lₖ)` | small = consistent, large = one split would've been unreliable |

```
   single split:        one L_test           →  could be lucky or unlucky
   k-fold:        L₁, L₂, ..., Lₖ  → average  →  the noise mostly cancels out
```

This is the same [generalization-gap](01-why-you-never-test-on-training-data.md) idea, just measured `k` times instead of once — you're no longer trusting a single roll of the dice for how you split your data.

**Check yourself:** Two models are compared with 5-fold cross-validation. Model A gets 0.90 ± 0.01, Model B gets 0.91 ± 0.09. Which result would you trust more as an estimate of real-world performance, and why?

**Next:** Module 10 complete. Continue to Module 11 — Feature Engineering (see [00-course-map.md](../00-course-map.md); not yet rewritten in this format).
