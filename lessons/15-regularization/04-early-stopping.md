# 15.4 — Early Stopping

**One-sentence idea:** watch how the model performs on data it hasn't trained on, and quit training the moment that number starts getting worse — even if the training score is still improving.

**Builds on:** [15.3 — Dropout](03-dropout.md)

## The picture

```
   loss
    │
    │      L_train  ╲
    │                ╲______________________  (keeps falling — model
    │                                            keeps memorizing more)
    │
    │      L_test    ╲            ╱‾‾‾‾‾‾‾╱
    │                 ╲__________╱‾‾‾‾‾‾╱     (falls, hits a floor,
    │                            ▲              then RISES — overfitting
    └──────────────────────────────────────▶     has started)
                       stop
                       HERE
                  (best L_test point)

   training past this point only helps L_train — it actively
   hurts L_test, which is the number that reflects real performance
```

## The everyday version

- Recall the exam-cramming analogy from [5.3 — Overfitting vs. Underfitting](../05-how-machines-learn/03-overfitting-vs-underfitting.md): a student who keeps re-reading the exact same practice papers past the point of diminishing returns starts memorizing quirks of those specific papers instead of the underlying concepts.
- Early stopping is the discipline of noticing exactly when that shift happens and stopping there — quitting while you're ahead, instead of studying until the practice-paper score hits 100% at the cost of real understanding.
- Concretely: after every chunk of training, check the model against a validation set it never trains on — this is the `L_test` measurement from [10.1 — Why You Never Test on Training Data](../10-model-evaluation/01-why-you-never-test-on-training-data.md). Keep a running record of the best `L_test` seen so far.
- As long as `L_test` keeps improving, keep training — the model is still learning the real pattern. The moment `L_test` starts consistently getting worse, stop and keep the weights from the best point, not the most recent point.

## Why you can't just watch the training loss

- `L_train` (the loss on data the model has already seen) will almost always keep falling the longer you train — there's nothing stopping a big enough model from continuing to squeeze out a slightly better fit on exact examples it's memorizing.
- That falling `L_train` number tells you nothing about whether the model is still learning the general pattern or has moved on to memorizing noise — the gap between `L_train` and `L_test` is the actual overfitting signal, exactly as covered in [5.3](../05-how-machines-learn/03-overfitting-vs-underfitting.md) and [15.1](01-why-bigger-models-overfit-more.md).
- Early stopping is the cheapest regularization technique in this entire module: it costs no extra computation per step, requires no penalty term like [15.2](02-l1-l2-penalties.md), and no architectural change like [15.3](03-dropout.md) — it's purely a decision about *when to stop*, based on a measurement you were already tracking.

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| loss on data the model trains on | `L_train` | keeps falling with more training, almost by definition |
| loss on held-out validation data | `L_test` | the real signal — from [10.1](../10-model-evaluation/01-why-you-never-test-on-training-data.md) |
| best validation loss seen so far | `best_L_test` | updated every time a new low is reached |
| when to stop | `L_test` rises for several checks in a row while `best_L_test` no longer improves | the point where further training only widens the [overfitting gap](../05-how-machines-learn/03-overfitting-vs-underfitting.md) |

```
for each training checkpoint:
    measure L_test
    if L_test < best_L_test:
        best_L_test ← L_test
        save current weights as "best so far"
    else if L_test has failed to improve for several checks in a row:
        STOP — restore the saved "best so far" weights
```

**Check yourself:** A model's `L_train` keeps falling smoothly for 100 epochs, but its `L_test` reaches its lowest point at epoch 40 and rises steadily afterward. Which epoch's weights should you actually keep, and why?

**Next:** Module 15 complete. Continue to Module 16 — CNNs (see [00-course-map.md](../00-course-map.md); not yet rewritten in this format).
