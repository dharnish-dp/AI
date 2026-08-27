# 8.3 — Boosting vs. a Random Forest

**One-sentence idea:** forests mainly fix a model that's too erratic by averaging many independent guesses, while boosting mainly fixes a model that's too simple by sequentially correcting its errors — and boosting can overfit if you let it run too long.

**Builds on:** [8.2 — Weak Learners, Added One at a Time](02-weak-learners-added-one-at-a-time.md)

## The picture

```
   RANDOM FOREST                          GRADIENT BOOSTING
   ─────────────                          ─────────────────
   many independent trees                 many DEPENDENT trees,
   averaged together                      each fixing the last's error

   variance ↓↓↓  (averaging cancels       bias ↓↓↓  (each round removes
   out each tree's random noise)          more of the systematic error)

   adding more trees:                     adding more trees:
   accuracy levels off, rarely            accuracy keeps improving...
   gets WORSE                             ...then starts memorizing noise
                                           and test error creeps back UP
```

## The everyday version

- Recall [5.3 — Overfitting vs. Underfitting](../05-how-machines-learn/03-overfitting-vs-underfitting.md): a model can fail by being too simple (underfit, high bias) or by memorizing noise (overfit, high variance).
- A **random forest** is a crowd of independent, slightly-too-noisy guessers. Averaging their guesses cancels out most of the noise — it's a variance-reduction machine. Adding more trees almost never hurts; it just keeps averaging out more noise.
- **Boosting** starts from a deliberately weak, biased guess and spends every round chasing down the error that's still left. It's a bias-reduction machine. But because each tree fits the residual *from the actual training data*, if you run it for too many rounds, later trees stop correcting real patterns and start correcting the training set's random noise — the model has started to memorize, not learn, exactly the overfitting failure mode from [5.3](../05-how-machines-learn/03-overfitting-vs-underfitting.md).
- That's why boosting needs a watchful eye during training (checking accuracy on held-out data round by round) — a forest is comparatively "set it and forget it."

## Choosing between them

- **Reach for a random forest** when you want a strong result with little tuning, a robust default, and you're not going to babysit the training process closely.
- **Reach for boosting** when you have time to tune the learning rate and number of rounds, and you need the extra accuracy that comes from directly attacking the remaining error — this is why boosted trees (XGBoost, LightGBM, CatBoost) win the majority of competitions on structured/tabular data.
- Both are ensembles of trees, but they attack opposite failure modes: a forest can't fix a model that's fundamentally too simple (averaging many bad guesses still gives a bad guess); boosting can't fix noise the way averaging does (a bad tree's mistake becomes part of the residual every later tree has to work around).

## From words to math

| Question | Random forest | Gradient boosting |
|---|---|---|
| How are trees combined? | average / vote (parallel) | running sum, scaled by `η` (sequential — [8.2](02-weak-learners-added-one-at-a-time.md)) |
| What does each tree target? | the original `y`, on a resampled dataset | the current residual, `y - ŷ` ([8.1](01-learning-from-the-last-models-mistakes.md)) |
| Main effect of adding more trees | ↓ variance, bias roughly unchanged | ↓ bias, until it starts ↑ variance |
| Failure mode if pushed too far | rarely gets worse | overfits — the [5.3](../05-how-machines-learn/03-overfitting-vs-underfitting.md) gap between train and test error grows |

```
   forest:    ŷ  =  (1/K) Σ_{k=1}^{K} tree_k(x)              — K independent trees, averaged
   boosting:  ŷ  =  ŷ₀ + η Σ_{m=1}^{M} tree_m(x)             — M dependent trees, summed
```

The forest formula has no notion of "order" — shuffle the K trees and the average is identical. The boosting formula is inherently ordered — tree `m` only exists because of the residual left by trees `1..m-1`.

**Check yourself:** You train a gradient boosting model for 5,000 rounds. Training error keeps dropping the whole time, but test error starts rising after round 800. What is this, and which earlier module gave it a name?

**Next:** Module 8 complete. Continue to Module 9 — Unsupervised Learning (see [00-course-map.md](../00-course-map.md); not yet rewritten in this format).
