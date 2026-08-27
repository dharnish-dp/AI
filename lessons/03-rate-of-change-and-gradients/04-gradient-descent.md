# 3.4 — Gradient Descent

**One-sentence idea:** gradient descent is just repeatedly stepping downhill using the gradient, a little at a time, until you stop improving.

**Builds on:** [3.3 — The Gradient](03-the-gradient.md)

## The picture

```
   loss
    │╲
    │ ╲
    │  ●───╲            each ● is one step:
    │       ●──╲          1. feel the slope (gradient)
    │           ●─╲        2. step a little, opposite the slope
    │              ●╲      3. repeat from your new spot
    │                ●━━━●━━●___  ← steps shrink as the
    │                              ground flattens out
    └──────────────────────────────▶ weight
```

## The everyday version

- Back on the foggy hillside: feel the slope, take one small step downhill, then stop and feel the slope again from your *new* spot — the slope itself may have changed.
- Repeat this over and over: feel, step, feel, step.
- Eventually the ground flattens out under your feet and further steps stop helping much — you've reached (something close to) the bottom.

Gradient descent applies this same feel-step-repeat loop to a model's weights:

1. Compute the gradient of the loss with respect to every weight.
2. Nudge every weight a small amount **opposite** its gradient entry (opposite, because the gradient points uphill and you want to go down).
3. Recompute the loss and gradient at the new weights.
4. Repeat, over and over, until the loss stops going down by much.

```python
weight = weight - step_size * gradient   # one nudge, opposite the gradient
```

`step_size` controls how big each step is — too big and you can overshoot the bottom and bounce around; too small and it takes forever to get there. This one line, repeated thousands of times, is the entire mechanism behind training every model in this course.

## From words to math

Using `∇L(θ)` from [3.3](03-the-gradient.md), the update for the *entire* weight vector at once is written:

```
      θ  ←  θ  -  η · ∇L(θ)
      │        │     │
      │        │     └── gradient (which way is uphill)
      │        └──────── learning rate, η ("eta") — how big a step
      └───────────────── "gets updated to" (not equality —
                          left side is the NEXT value of θ)
```

`η` is the conventional symbol for what the worked examples call `step_size`. This single line, applied over and over, is the update rule cited by name in essentially every ML paper you'll ever read — it is not a simplification of the real algorithm, it *is* the real algorithm.

**Check yourself:** Why does the update subtract the gradient rather than add it?

**Next:** Module 3 complete. Continue to Module 4 — Probability and Statistics (see [00-course-map.md](../00-course-map.md); not yet rewritten in this format).
