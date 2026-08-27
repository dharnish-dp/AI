# 14.2 — Learning Rate

**One-sentence idea:** the learning rate controls how big each step down the slope is, and getting it wrong in either direction wrecks training in its own distinct way.

**Builds on:** [14.1 — Gradient Descent at Neural-Network Scale](01-gradient-descent-at-neural-network-scale.md)

## The picture

```
   loss
    │╲                    TOO BIG (η too high)
    │ ╲              ╱╲          ╱╲
    │  ╲            ╱  ╲        ╱  ╲
    │   ●──╲       ●    ╲      ╱    ╲     ← overshoots the bottom
    │       ╲     ╱      ●    ╱      ●       every step, sometimes
    │        ●   ╱        ╲  ╱        ╲      bounces even HIGHER
    └─────────────────────────────────────▶ weight

   loss
    │╲                    TOO SMALL (η too low)
    │ ╲
    │  ●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●   ← inches forward,
    │                                          barely moves after
    │                                          thousands of steps
    └─────────────────────────────────────▶ weight

   loss
    │╲                    JUST RIGHT
    │ ╲
    │  ●───╲
    │       ●──╲
    │           ●─╲
    │              ●━━●━●___                ← smooth, steady descent
    └─────────────────────────────────────▶ weight    that settles near the bottom
```

## The everyday version

- Walking downhill in fog, from [3.4](../03-rate-of-change-and-gradients/04-gradient-descent.md): feel the slope, take a step, feel again.
- The learning rate is *how big that step is*.
  - **Too big a step:** you stride so far past where you're standing that you leap clean over the valley floor and land partway up the *other* side — sometimes higher than where you started. Repeat, and you bounce back and forth, occasionally flying further out each time.
  - **Too small a step:** you shuffle forward a millimeter at a time. You're technically always moving downhill, but at that pace it could take forever to reach the bottom.
  - **Just right:** each step covers meaningful ground without overshooting the valley, so you glide down and settle near the bottom.

## What each failure looks like in a real loss curve

- **Too big:** the loss number, printed every step, jumps around wildly — sometimes going *up* for several steps in a row — or explodes toward infinity (often shown as `NaN`, "not a number," once the weights blow up too far).
- **Too small:** the loss decreases, but painfully slowly — after thousands of steps it's barely lower than where it started, and you can't tell if training is broken or just slow.
- **Just right:** the loss drops quickly at first, then the drops get smaller and smaller as it approaches its best value — a smooth curve, not a jagged or flat one.

## Why one fixed number is hard to pick in advance

- The ideal step size depends on the *steepness* of the loss surface at your current position — and that steepness is different at every point, and different for every weight.
- A rate that's perfect for a gentle slope is "too small" on a steep one, and a rate that's safe on a steep slope crawls on a gentle one.
- This is exactly the problem [14.3 — Momentum](03-momentum.md) and [14.4 — Adam](04-adam.md) each try to fix, from different angles, so you don't have to hand-pick one perfect number that works everywhere.

## From words to math

Recall the update rule from [3.4 — Gradient Descent](../03-rate-of-change-and-gradients/04-gradient-descent.md):

```
   θ  ←  θ  -  η · ∇L(θ)
            │     │
            │     └── gradient: which way is uphill, and how steep
            └──────── learning rate, η — the ONLY thing this lesson is about
```

| `η` value | Effect on `η · ∇L(θ)` | Result |
|---|---|---|
| too large | the step overshoots the distance to the true minimum | oscillation, or divergence to `NaN` |
| too small | the step covers only a tiny fraction of the useful distance | painfully slow convergence |
| well-tuned | the step covers most of the useful distance without passing it | smooth, fast descent to near the minimum |

**Check yourself:** You're watching a loss curve that bounces between 0.5 and 3.0 every step, never settling. Is the learning rate more likely too big or too small, and what would you try first?

**Next:** [14.3 — Momentum](03-momentum.md)
