# 7.4 — A Random Forest Is Many Trees Voting

**One-sentence idea:** a random forest trains many overfit trees on slightly different random slices of the data and features, then averages their answers — the individual trees' random mistakes cancel out, leaving the shared, real pattern behind.

**Builds on:** [7.3 — Why a Single Tree Overfits](03-why-a-single-tree-overfits.md)

## The picture

```
   training data: [s1, s2, s3, s4, s5, s6, s7, s8, s9, s10]

   Tree 1 trains on a random resample: [s1,s3,s3,s7,s2,s9,s5,s1,s8,s6]
   Tree 2 trains on a different one:   [s4,s7,s2,s2,s9,s1,s6,s3,s10,s4]
   Tree 3 trains on yet another:       [s9,s5,s6,s1,s3,s7,s2,s8,s5,s7]
                       (sampling WITH replacement — "bootstrap")

   each tree ALSO only considers a random subset of features at each split

   Tree 1 predicts:  380  402  421  399  390     ← each one overfits,
   Tree 2 predicts:  395  389  415  408  385        each one wrong in a
   Tree 3 predicts:  372  410  430  391  402        different, random way
   ────────────────────────────────────────
   AVERAGE:          382  400  422  399  392    ← random errors cancel
   true price:       380  400  420  400  390    ← very close!
```

## The everyday version

- Ask one person to guess the weight of an ox and they'll likely be off by a fair amount, in some random direction. Ask a hundred people and average their guesses, and the average is usually much closer to the true weight than almost any single person's guess — random overestimates and underestimates cancel out. This is the same "wisdom of the crowd" idea, applied to trees.
- Each individual tree in the forest is deliberately allowed to [overfit](03-why-a-single-tree-overfits.md) — it's grown deep, with no strict limit. Overfitting isn't the problem here, because no single tree's answer is used alone.
- What makes the errors cancel is that each tree is *different*:
  - **Bagging** (bootstrap aggregating): each tree trains on a random resample of the training rows, drawn with replacement, so each tree sees a slightly different dataset.
  - **Feature randomness**: at every split, each tree is only allowed to consider a random subset of the features (commonly `√(number of features)`), not all of them.
- Different data, different allowed features → different trees, making different, largely independent mistakes. Averaging (regression) or majority-voting (classification) across hundreds of such trees keeps the pattern all the trees agree on and washes out the noise that only one or two of them latched onto.
- This directly targets the [high-variance overfitting](03-why-a-single-tree-overfits.md) problem of a single tree: instead of preventing any one tree from overfitting, the forest makes many differently-overfit trees and lets averaging do the work that pruning a single tree would otherwise have to do alone.

## Why the errors need to be *different*, not just numerous

- If every tree in the forest saw the exact same data and considered the exact same features every time, they'd all make roughly the *same* mistakes — averaging identical mistakes doesn't cancel anything.
- Bagging and feature randomness both exist purely to make the trees' errors as uncorrelated as possible, so that averaging actually has something to cancel.
- More trees always helps at least a little (never hurts, in expectation) — but the benefit shrinks fast. Going from 10 trees to 100 helps a lot; going from 100 to 1000 barely moves the needle, because most of the "independent randomness" has already been averaged away.

## From words to math

Each tree's prediction has some variance `σ²` (how much it would change if retrained on a new random sample), and any two trees' predictions share some correlation `ρ` (because their bootstrap samples overlap). Averaging `B` trees gives:

| Plain English | Symbol | Meaning |
|---|---|---|
| variance of one tree's prediction | `σ²` | how unstable a single tree is |
| correlation between two trees' predictions | `ρ` | how similar their mistakes are |
| variance of the forest's averaged prediction | `Var(f̄) = σ²/B + ρσ²(B-1)/B` | shrinks as `B` grows, but not to zero |

```
As B → ∞:   Var(f̄)  →  ρσ²        (a floor — NOT zero)
```

The `σ²/B` term — the part driven by each tree's *independent* randomness — shrinks toward zero as you add trees; that's the averaging effect in the picture above. But the `ρσ²` part never goes away, because it comes from whatever the trees still have in common. This is exactly why feature randomness matters: it's the one lever (not `n_estimators`) that lowers `ρ` itself, pushing that floor down further than bagging alone ever could.

**Check yourself:** If two forests have the same per-tree variance `σ²` but Forest A's trees are more correlated (`ρ = 0.4`) than Forest B's (`ρ = 0.1`), which forest's accuracy keeps improving more as you add trees, and which one hits a higher floor no matter how many trees you add?

**Next:** Module 7 complete. Continue to Module 8 — Gradient Boosting (see [00-course-map.md](../00-course-map.md); not yet rewritten in this format).
