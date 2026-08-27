# 14.1 — Gradient Descent at Neural-Network Scale

**One-sentence idea:** computing the exact gradient over an entire huge dataset before every single step is too slow, so real training estimates the gradient from a small random batch instead.

**Builds on:** [13.3 — Backprop as Passing Blame Backward](../13-backpropagation/03-backprop-as-passing-blame-backward.md)

## The picture

```
   FULL-BATCH GRADIENT DESCENT              MINI-BATCH (SGD)
   (exact, but slow)                        (approximate, but fast)

   all 1,000,000 examples                   random 32 examples
   ┌─┬─┬─┬─┬─┬─┬─┬─┬─┬─┬─┬─┬───┐             ┌─┬─┬─┐
   │ │ │ │ │ │ │ │ │ │ │ │ │...│             │ │ │ │   ← pick a fresh random
   └─┴─┴─┴─┴─┴─┴─┴─┴─┴─┴─┴─┴───┘             └─┴─┴─┘     handful each step
         │                                        │
         ▼ one pass through ALL of it              ▼ one pass through 32
   ┌──────────────┐                          ┌──────────────┐
   │ one gradient │  → 1 step                │ one gradient │  → 1 step
   └──────────────┘                          └──────────────┘
   1,000,000 examples per step                32 examples per step
   → few, very slow, very exact steps         → many, fast, slightly noisy steps
```

## The everyday version

- Imagine a chef tasting a giant pot of soup to decide "does it need more salt?"
  - **Full-batch:** drink the *entire* pot before deciding. Perfectly accurate, but you can only make one decision per pot — and the pot is enormous.
  - **Mini-batch:** take one spoonful, taste it, adjust, take another spoonful from a different part of the pot, adjust again.
- Each spoonful gives an *estimate* of the whole pot's saltiness, not the exact truth — but it's close enough, and you get to adjust far more often.
- More frequent, slightly-noisy adjustments beat rare, perfectly-accurate ones, because you cover the same amount of "tasting" while making many more corrections along the way.

## Why full-batch breaks down at scale

- [3.4 — Gradient Descent](../03-rate-of-change-and-gradients/04-gradient-descent.md) described the loop as: compute the gradient, step opposite it, repeat.
- That lesson quietly assumed "compute the gradient" meant using *every* training example each time.
- With a dataset of a few dozen rows, that's instant. With millions of images or billions of tokens, computing one gradient this way can take minutes to hours — for a *single* step. Training needs thousands of steps.
- The fix: instead of averaging the gradient over all examples, average it over a small random **batch** — often 32, 64, or 256 examples — and take a step from that estimate.

## Mini-batch / stochastic gradient descent (SGD)

- **Stochastic** just means "based on randomness" — each batch is a random sample of the full dataset, so each gradient estimate is slightly different from the true, full-dataset gradient.
- The steps get noisier (each one is only an estimate), but there are vastly more of them, and each one is vastly cheaper to compute.
- One full pass through the *entire* dataset, one mini-batch at a time, is called an **epoch**. Training typically runs many epochs.

```
   for each epoch:
       shuffle the dataset
       split it into small batches
       for each batch:
           compute the gradient using ONLY this batch
           step the weights opposite that gradient   ← same update rule as 3.4,
                                                          just a cheaper gradient
```

- The weight-update line itself doesn't change at all from [3.4](../03-rate-of-change-and-gradients/04-gradient-descent.md) — `θ ← θ - η·∇L(θ)`. What changes is *which examples* go into computing `∇L(θ)` each time.

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| all training examples | `D` | the full dataset |
| one small random slice of `D` | `B` | a mini-batch, e.g. 32 examples |
| gradient using everything | `∇L(θ; D)` | exact, but expensive per step |
| gradient using one batch | `∇L(θ; B)` | an unbiased *estimate* of `∇L(θ; D)` |
| the update rule | `θ ← θ - η·∇L(θ; B)` | identical shape to [3.4](../03-rate-of-change-and-gradients/04-gradient-descent.md), just fed a cheaper gradient |

"Unbiased estimate" means: on average, across many random batches, `∇L(θ; B)` points in the same direction as the true `∇L(θ; D)` — it's just noisier on any single batch, the way one spoonful of soup is a noisy-but-fair estimate of the whole pot.

**Check yourself:** Why does using a random mini-batch instead of the full dataset make each individual step *less accurate* but make training overall *faster*?

**Next:** [14.2 — Learning Rate](02-learning-rate.md)
