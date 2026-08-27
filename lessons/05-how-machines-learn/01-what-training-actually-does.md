# 5.1 — What Training Actually Does

**One-sentence idea:** training is just gradient descent, repeatedly, using the loss you're trying to shrink.

**Builds on:** [4.4 — What a Loss Function Measures](../04-probability-and-statistics/04-what-a-loss-function-measures.md)

## The picture — every piece from Modules 1-4, in one loop

```
   ┌─────────────────────────────────────────────────────────┐
   │                                                         │
   │   1. Show the model a batch of examples                │
   │              │                                          │
   │              ▼                                          │
   │   2. Compute the loss  (how wrong were the guesses?)   │
   │              │                                          │
   │              ▼                                          │
   │   3. Compute the gradient of that loss, per weight     │
   │              │                                          │
   │              ▼                                          │
   │   4. Nudge every weight opposite its gradient           │
   │              │                                          │
   │              └───────────── repeat thousands of times ──┘
   │
   ▼
   loss stops meaningfully shrinking → training is "done"
```

## Putting the pieces together

You now have every piece needed to describe training precisely, without hand-waving:

- A model is a function with weights ([1.2](../01-ml-mindset/02-what-is-a-model.md)).
- A loss function measures how wrong its guesses are ([4.4](../04-probability-and-statistics/04-what-a-loss-function-measures.md)).
- The gradient tells you, for every weight, which direction reduces that loss ([3.3](../03-rate-of-change-and-gradients/03-the-gradient.md)).
- Gradient descent repeatedly nudges every weight opposite its gradient ([3.4](../03-rate-of-change-and-gradients/04-gradient-descent.md)).

Nothing else is happening under the hood. A "training run" that takes hours or days is the four-step loop above, repeated an enormous number of times, on an enormous number of weights.

## From words to math

Every symbol from the last four lessons collapses into one line, repeated until `L(θ)` stops shrinking:

```
   θ  ←  θ  -  η ∇L(θ)               where    L(θ)  =  (1/n) Σᵢ loss(yᵢ, f(xᵢ; θ))
```

Read the right side as: *the average, over all `n` training examples, of how wrong the model's guess `f(xᵢ; θ)` was compared to the true `yᵢ`* — using whichever loss (MSE, cross-entropy, ...) fits the task, per [4.4](../04-probability-and-statistics/04-what-a-loss-function-measures.md). Every ML paper's "training objective" section is, underneath the specifics, this same average-loss-plus-gradient-descent shape.

**Check yourself:** If the loss stops decreasing between one round of this loop and the next, what does that suggest about where the model currently is (relative to the "downhill" idea from [3.2](../03-rate-of-change-and-gradients/02-slope-tells-you-which-way-to-go.md))?

**Next:** [5.2 — Gradient Descent, Step by Step](02-gradient-descent-step-by-step.md)
