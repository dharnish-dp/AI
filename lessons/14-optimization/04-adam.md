# 14.4 — Adam

**One-sentence idea:** Adam is the optimizer most people default to because it combines momentum's "keep moving the way you were going" with a per-weight step size that automatically shrinks for noisy weights and grows for steady ones.

**Builds on:** [14.3 — Momentum](03-momentum.md)

## The picture

```
   ONE FIXED LEARNING RATE FOR EVERYONE          ADAM: EVERY WEIGHT GETS ITS
   (plain gradient descent / momentum)            OWN EFFECTIVE STEP SIZE

   weight A: big, noisy gradients                 weight A: big, noisy gradients
      step ●━━●━━━━●━━━━━━●   (same size          step ●─●─●─●   (Adam shrinks
             step every time,                              its steps automatically —
             regardless of noise)                          "calm down, you're jumpy")

   weight B: small, steady gradients               weight B: small, steady gradients
      step ●─●─●─●─●─●─●─●   (same tiny           step ●━━●━━●━━●   (Adam enlarges
             step every time,                              its steps automatically —
             even though it could move faster)             "you're reliable, go faster")
```

## The everyday version

- Momentum ([14.3](03-momentum.md)) gives every weight the same idea: "keep moving the way you were going." But it still uses one shared learning rate for every weight, everywhere.
- Adam adds a second idea on top: watch each weight's *own* gradient history, and give jumpy, unpredictable weights smaller steps while giving calm, consistent weights relatively bigger steps.
- Everyday version: think of adjusting the temperature knobs on several different showers at once.
  - One knob is wildly sensitive — the tiniest turn swings the water from freezing to scalding. You learn to nudge it in *tiny* increments.
  - Another knob barely responds — you have to crank it a lot to notice any change. You learn to turn it in *big* increments.
  - You don't use the same-size turn on both knobs — you calibrate your adjustment to how touchy each knob has been recently. That's what Adam does automatically, per weight, using recent gradient history instead of a person's judgment.

## The two ingredients, combined

- **Ingredient 1 — momentum:** a running average of recent gradients (from [14.3](03-momentum.md)), so the direction is smoothed and builds up speed in a consistent direction.
- **Ingredient 2 — adaptive step size:** a running average of recent *squared* gradients, used to divide the step. Squaring throws away direction and keeps only *size*, so this tracks "how big and noisy has this weight's gradient been lately?" — regardless of sign.
  - Divide the step by that size-tracker: a weight with a history of big gradients gets its step shrunk (dividing by something big). A weight with a history of small gradients gets its step enlarged (dividing by something small).
- Adam's step for each weight = momentum's smoothed direction, rescaled by that weight's own personal "how touchy has this one been" factor.

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| smoothed direction (momentum) | `m` | running average of recent gradients — same idea as `v` in [14.3](03-momentum.md) |
| smoothed *size* of recent gradients | `v` | running average of recent *squared* gradients — tracks noisiness, not direction |
| the weight update | `θ ← θ - η · m / (√v + ε)` | step in the smoothed direction `m`, rescaled down when `v` (recent gradient size) is large, rescaled up when `v` is small |
| `ε` (epsilon) | a tiny constant, e.g. `1e-8` | just prevents dividing by zero when `v` is near zero |

```
   m  ←  smoothed gradient direction        (the momentum part)
   v  ←  smoothed squared-gradient size      (the "how noisy has this weight been" part)

   θ  ←  θ  -  η · m / (√v + ε)
                   │      │
                   │      └── big recent gradients → big √v → step shrinks
                   └───────── smoothed direction, same role as momentum's v
```

- In practice you almost never hand-tune the smoothing amounts for `m` and `v` — the defaults used everywhere (`β₁ = 0.9`, `β₂ = 0.999`) work well across nearly all problems. The one thing usually still worth adjusting is the learning rate `η` itself, from [14.2](02-learning-rate.md).
- This is why Adam is the "reach for this first" optimizer: it gets momentum's smoothing and per-weight step-size calibration essentially for free, without needing you to hand-pick a single learning rate that's perfect for every weight in the network at once.

**Check yourself:** Two weights have very different recent gradient histories — one noisy and large, one small and steady. Why does Adam give them different effective step sizes even though both use the same `η`?

**Next:** Module 14 complete. Continue to Module 15 — Regularization (see [00-course-map.md](../00-course-map.md); not yet rewritten in this format).
