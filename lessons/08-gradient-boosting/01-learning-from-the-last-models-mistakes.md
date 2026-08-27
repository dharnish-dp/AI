# 8.1 — Learning From the Last Model's Mistakes

**One-sentence idea:** boosting builds one small model at a time, and each new one's only job is to predict what the previous models got wrong.

**Builds on:** [7.4 — A Random Forest Is Many Trees Voting](../07-trees-and-forests/04-a-random-forest-is-many-trees-voting.md)

## The picture

```
   RANDOM FOREST (Module 7)              GRADIENT BOOSTING (this lesson)

   tree A ─┐                              tree 1  →  predicts y
   tree B ─┼─▶ average/vote ─▶ prediction  │
   tree C ─┘                               ▼
                                       residual r₁ = y - ŷ₁  (what tree 1 missed)
   all trees built AT ONCE,                │
   independently, on shuffled data         ▼
   → combined by averaging             tree 2  →  predicts r₁ (not y!)
                                            │
                                            ▼
                                       residual r₂ = r₁ - ŷ₂  (still smaller)
                                            │
                                            ▼
                                       tree 3  →  predicts r₂  ...and so on
```

## The everyday version

- A random forest is a room full of independent experts who never talk to each other, each guessing the house price on their own; you average their guesses.
- Boosting is a **relay of specialists**, each one hired specifically to fix what the last one got wrong:
  - Specialist 1 gives a rough guess.
  - Specialist 2 doesn't guess the price — they look at *how far off* specialist 1 was, and try to predict *that error*.
  - Specialist 3 looks at how far off specialist 1 + 2 still are combined, and predicts *that* remaining error.
  - And so on.
- Each specialist is small and not very good on their own — a "weak learner" — but stacking their corrections one after another produces a strong combined prediction.
- This is the opposite structure of a forest: forests are **parallel and independent** (reduces noise by averaging many different guesses); boosting is **sequential and dependent** (reduces the systematic error, or bias, that's still left over after each round).

## A concrete numeric pass

- True price: **$400,000**.
- Round 0 — start with the simplest possible prediction, the mean of all training prices: **$350,000**.
- The **residual** — what's left unexplained — is `400,000 - 350,000 = $50,000`.
- Round 1 — train a small tree whose target is that residual, `$50,000`, not the original `$400,000`. Say it predicts `$45,000`.
- New combined prediction: `350,000 + 45,000 = $395,000`.
- New residual: `400,000 - 395,000 = $5,000` — much smaller than the `$50,000` you started with.
- Round 2's tree is trained on *this* `$5,000`, and the process repeats, shrinking the leftover error a little more each round.

Notice the target changes every round: round 1's tree never sees "$400,000" as its label — only the error so far.

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| the true value | `y` | what we're trying to predict |
| the ensemble's prediction so far | `ŷ` | sum of every tree built up to this round |
| what's left unexplained | `r = y - ŷ` | the **residual** — this round's training target |
| the new tree | `tree_next(x)` | trained to predict `r`, not `y` |

```
   ŷ_new  =  ŷ_old  +  tree_next(x)     ← trained on r = y - ŷ_old
```

Each round replaces `ŷ_old` with `ŷ_new` and recomputes a fresh, smaller residual — exactly the shrinking `$50,000 → $5,000 → ...` sequence above, repeated for as many rounds as you choose.

**Check yourself:** A forest's trees are all trained to predict the same target (`y`) on different data samples. What does each new tree in boosting get trained to predict instead, and why does that make the trees sequential rather than independent?

**Next:** [8.2 — Weak Learners, Added One at a Time](02-weak-learners-added-one-at-a-time.md)
