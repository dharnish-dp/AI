# 8.2 — Weak Learners, Added One at a Time

**One-sentence idea:** a boosted model's final prediction is just a running total of many small trees' outputs, each one shrunk by a learning rate before it's added in.

**Builds on:** [8.1 — Learning From the Last Model's Mistakes](01-learning-from-the-last-models-mistakes.md)

## The picture

```
   ŷ  =  ŷ₀  +  η·tree₁(x)  +  η·tree₂(x)  +  η·tree₃(x)  +  ...

         ▲          ▲              ▲              ▲
      starting    small nudge   another small   another small
      guess       toward the    nudge, on top   nudge, on top
      (mean of y) residual      of that          of that

   each tree is "weak" on its own — shallow, a handful of splits —
   but the RUNNING SUM after hundreds of rounds is strong
```

## The everyday version

- Think of correcting a rough sketch with many thin pencil strokes instead of one bold line.
- One stroke barely changes the drawing — that's the "weak" part. But hundreds of small, well-aimed strokes, laid on top of each other, eventually produce something detailed and accurate.
- Each "stroke" here is a shallow tree (often just a handful of splits) predicting the current residual from [8.1](01-learning-from-the-last-models-mistakes.md).
- Before adding a stroke to the drawing, you scale it down — you don't want one stroke to overcorrect and wreck what's already there. That scaling factor is the **learning rate**.
- This is exactly the same knob as `step_size` / `η` from [3.4 — Gradient Descent](../03-rate-of-change-and-gradients/04-gradient-descent.md): too large, and one tree's correction overshoots and the predictions oscillate; too small, and you need many more trees to get anywhere, but the fit is smoother and less prone to memorizing noise.

## Boosting IS gradient descent — just taking steps with trees instead of numbers

- In [3.4](../03-rate-of-change-and-gradients/04-gradient-descent.md), gradient descent nudges a weight `θ` a little in the direction that most reduces the loss: `θ ← θ - η·∇L(θ)`.
- Gradient boosting does the *same* feel-the-slope-and-step-downhill idea, but instead of stepping in "weight space" (adjusting a handful of numbers), it steps in **function space** — the "step" itself is an entire small tree, added to the running prediction.
- The residual `y - ŷ` used to train each new tree is, for squared-error loss, exactly the negative gradient of the loss with respect to the current prediction — training a tree on the residual *is* computing "which direction reduces loss the most" and stepping that way.
- So each round of boosting is one gradient-descent step, where the step direction is approximated by a tree instead of read straight off a formula — which is also why it generalizes to any loss you can take a derivative of, not just squared error.

```
   weight-space gradient descent:   θ      ←  θ      -  η · ∇L(θ)
   function-space gradient boosting: ŷ(x)  ←  ŷ(x)   +  η · tree(x)
```

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| starting prediction | `ŷ₀` | usually the mean of `y` |
| the m-th weak learner | `tree_m(x)` | a shallow tree trained on the current residual |
| how much of each tree to trust | `η` | the learning rate, same role as `step_size` in [3.4](../03-rate-of-change-and-gradients/04-gradient-descent.md) |
| the number of rounds | `M` | how many trees get added |

```
   ŷ(x)  =  ŷ₀  +  η · Σ_{m=1}^{M} tree_m(x)
```

A typical setting uses a small `η` (like `0.05`–`0.1`) and a large `M` (hundreds to thousands of trees) — many tiny, trustworthy steps rather than a few big, risky ones.

**Check yourself:** If you double the learning rate `η` but keep the number of trees `M` fixed, does the model's total correction after `M` rounds get larger or smaller, and what earlier lesson's "too big a step" failure mode does that resemble?

**Next:** [8.3 — Boosting vs. a Random Forest](03-boosting-vs-a-random-forest.md)
