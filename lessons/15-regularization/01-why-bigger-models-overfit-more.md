# 15.1 — Why Bigger Models Overfit More

**One-sentence idea:** a model with more knobs to turn has more room to memorize the noise in its training data instead of learning the actual pattern.

**Builds on:** [14.4 — Adam](../14-optimization/04-adam.md)

## The picture

```
   FEW KNOBS (small model)              MANY KNOBS (huge model)
   y│  x  x                             y│  x    x
    │ x ────── x                         │ x╲  ╱╲╱  x
    │x   x   x                            │x ╲╱  ╲  ╱x
    │  x   x                              │   ╲x  ╲╱
    └──────────▶ x                        └──────────▶ x

   only a few ways to bend the          enough knobs to bend the line
   line — it CAN'T trace every          through every single point,
   single training point exactly        including the random noise

   → forced to settle for the          → happily traces noise because
     general trend                        it has the capacity to
```

## The everyday version

- Picture two students given the same 20 practice problems and told to build a "rule" for solving any problem of that type.
- Student A is only allowed to write a rule using 3 words. They can't possibly encode all 20 specific problems — they're forced to find the actual shared pattern.
- Student B is allowed to write a rule as long as they want — thousands of words. They can literally write out "if the problem looks exactly like #1, answer X; if it looks exactly like #2, answer Y; …" That's not a rule, it's a memorized answer key.
- Student B scores 100% on the 20 practice problems and fails the real exam, because their "rule" never captured the actual pattern — it captured the specific 20 examples, including whatever random quirks were in them.
- A model's number of weights is exactly this "how many words am I allowed" budget. More weights = more capacity to write an answer key instead of a rule.

## Why capacity and data size are a ratio, not two separate numbers

- This isn't "big models are bad" — it's "big model + small dataset" that's dangerous.
- The same million-weight network that overfits wildly on 500 training examples can generalize beautifully on 50 million examples, because with that much data, memorizing every example stops being a shortcut — there's too much of it, and the only way to do well is to actually find the pattern.
- This is the same overfitting failure mode named in [5.3 — Overfitting vs. Underfitting](../05-how-machines-learn/03-overfitting-vs-underfitting.md): a large gap between `L_train` and `L_test`. What's new in this lesson is *why* it happens — it's a direct consequence of how many adjustable weights the model has relative to how much data it's asked to learn from.
- Every technique in this module — the L1/L2 penalties, dropout, early stopping — is a different way of taking away some of that unnecessary freedom, without taking away so much that the model can't learn the real pattern at all.

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| how many adjustable numbers the model has | model capacity | roughly, the count of weights (`w`) it can tune |
| how many examples it's trained on | `N` | size of the training set |
| room to memorize instead of generalize | capacity vs. `N` | large capacity relative to `N` → high overfitting risk |
| the number this module tries to shrink | `L_test - L_train` | the generalization gap from [5.3](../05-how-machines-learn/03-overfitting-vs-underfitting.md) |

```
overfitting risk  ∝  (model capacity) / (amount of training data)
```

Nothing here is a strict formula to compute — it's the mental model every regularization technique in this module is built to fight against: shrink the effective capacity, without touching the data size or the underlying architecture.

**Check yourself:** A 10-million-weight network is trained on 200 examples, and a separate 10-million-weight network is trained on 20 million examples. Which one is at greater risk of overfitting, and why — even though both models have identical capacity?

**Next:** [15.2 — L1 and L2 Penalties](02-l1-l2-penalties.md)
