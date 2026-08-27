# 3.2 — Slope Tells You Which Way to Go

**One-sentence idea:** if you're trying to make a function's output as small as possible, the derivative tells you which direction to move the input to get there.

**Builds on:** [3.1 — What a Derivative Means](01-what-a-derivative-means.md)

## The picture

```
   loss
    │╲
    │ ╲                              ╱│
    │  ╲   ← positive slope here    ╱ │  ← negative slope here
    │   ╲    step BACKWARD         ╱  │    step FORWARD
    │    ╲   to go downhill      ╱    │    to go downhill
    │     ╲                    ╱      │
    │      ╲__________________╱       │
    │           (the valley floor —   │
    │            slope ≈ 0 here)      │
    └──────────────────────────────────▶ weight

   Rule, either side of the valley:  step OPPOSITE the slope's sign.
```

## The everyday version

- Imagine standing on a hillside in thick fog — you can't see the landscape, only feel the ground slope under your feet.
- You want to reach the valley floor (the lowest point). You don't need a map — just feel which way is downhill, step that way, repeat.
- The derivative is exactly that "feel of the slope under your feet."
  - If the derivative at your position is **positive** (ground rises as you move forward) → step **backward** to go downhill.
  - If it's **negative** (ground falls as you move forward) → step **forward** to go downhill.
- Either way, the rule is the same: **step in the direction opposite the derivative's sign.**

## Why this matters for ML

Recall from [1.2](../01-ml-mindset/02-what-is-a-model.md) that training means turning a model's weights to make its guesses less wrong, and that "less wrong" is measured by a loss. The derivative of the loss, with respect to a weight, tells you exactly which direction to nudge that weight to make the loss smaller — the "feel the slope, step downhill" idea, applied to the loss instead of a hillside.

## From words to math

This "step opposite the derivative" rule isn't a guess — it falls straight out of the definition from [3.1](01-what-a-derivative-means.md), rearranged:

```
f'(x) ≈  f(x) - f(x-h)              rearrange the derivative's
         ───────────────    ──▶     own definition to solve for
                h                   f(x-h) instead of f'(x)

                                     f(x - h)  ≈  f(x) - h·f'(x)
```

- If `f'(x)` is **positive**, subtracting `h·f'(x)` makes the right-hand side *smaller* than `f(x)`.
- So stepping in the `-f'(x)` direction is **guaranteed** to decrease the output, for small enough `h`.

That guarantee — not intuition alone — is why every optimizer subtracts the derivative rather than adds it.

**Check yourself:** If the derivative of the loss with respect to a weight is positive, should that weight increase or decrease to reduce the loss?

**Next:** [3.3 — The Gradient](03-the-gradient.md)
