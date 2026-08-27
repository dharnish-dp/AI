# 10.3 — The Confusion Matrix

**One-sentence idea:** every prediction a model makes falls into exactly one of four boxes — right or wrong, crossed with positive or negative — and that four-box grid is where accuracy, precision, and recall all come from.

**Builds on:** [10.2 — Accuracy Isn't Enough](02-accuracy-isnt-enough.md)

## The picture

```
                          ACTUALLY negative      ACTUALLY positive
                       ┌─────────────────────┬─────────────────────┐
   model SAID          │                     │                     │
   negative            │   TN                │   FN                │
                       │   True Negative     │   False Negative    │
                       │   correctly cleared │   MISSED a real one │
                       ├─────────────────────┼─────────────────────┤
   model SAID          │                     │                     │
   positive            │   FP                │   TP                │
                       │   False Positive    │   True Positive     │
                       │   a false alarm      │   caught a real one│
                       └─────────────────────┴─────────────────────┘

   accuracy  uses ALL FOUR boxes:      (TN + TP) / everything
   precision uses only the BOTTOM row: TP / (TP + FP)
   recall    uses only the RIGHT col:  TP / (TP + FN)
```

## The everyday version

- Every single prediction lands in exactly one box, decided by two independent facts: what the model *said*, and what was *actually true*.
- The diagonal (TN and TP) is where the model got it right. The off-diagonal (FP and FN) is where it got it wrong — and the two wrong boxes are wrong in *different* ways.
- **False Positive (FP):** model said positive, truth was negative — a false alarm.
- **False Negative (FN):** model said negative, truth was positive — a miss.
- These two errors are rarely equally costly. A smoke detector that false-alarms (FP) is annoying; one that misses a real fire (FN) is dangerous. The confusion matrix is what lets you see both error types separately instead of blending them into one accuracy number.

## Working the disease-screening numbers through the grid

- 100 patients screened, 20 truly diseased, 80 truly healthy.
- The model flags 25 as positive. Of those 25, 18 turn out to really be diseased.

```
                    ACTUALLY healthy      ACTUALLY diseased
                 ┌──────────────────────┬──────────────────────┐
   model says    │                      │                      │
   healthy       │   TN = 73             │   FN = 2              │
                 ├──────────────────────┼──────────────────────┤
   model says    │                      │                      │
   diseased      │   FP = 7              │   TP = 18             │
                 └──────────────────────┴──────────────────────┘

   check: 73 + 7 + 2 + 18 = 100  ✓  (every patient counted once)
```

- **Accuracy** = (18 + 73) / 100 = 0.91 — looks great.
- **Precision** = 18 / (18 + 7) = 0.72 — nearly 3 in 10 flagged patients are false alarms.
- **Recall** = 18 / (18 + 2) = 0.90 — 2 of the 20 truly sick patients were missed.
- The 0.91 accuracy alone hides both of those facts. Reading the full grid, or precision and recall together, does not.

## From words to math

| Grid box | Meaning | Feeds into |
|---|---|---|
| `TP` — true positive | said positive, was positive | numerator of both precision and recall |
| `FP` — false positive | said positive, was negative | denominator of precision only |
| `FN` — false negative | said negative, was positive | denominator of recall only |
| `TN` — true negative | said negative, was negative | numerator of accuracy only |

```
Accuracy   =  (TP + TN) / (TP + TN + FP + FN)     ← every box
Precision  =   TP       / (TP + FP)                ← bottom row only
Recall     =   TP       / (TP + FN)                ← right column only
```

Same four numbers, three different lenses — which is exactly why the grid, not any single formula, is the picture worth memorizing: every classification metric you'll ever meet is some slice of this same 2×2 table.

**Check yourself:** A model's confusion matrix is TN=50, FP=10, FN=5, TP=35. Compute its accuracy, precision, and recall.

**Next:** [10.4 — Cross-Validation](04-cross-validation.md)
