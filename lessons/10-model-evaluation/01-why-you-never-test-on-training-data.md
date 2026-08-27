# 10.1 — Why You Never Test on Training Data

**One-sentence idea:** to actually measure whether a model generalizes, you must judge it only on examples it never saw while learning.

**Builds on:** [5.3 — Overfitting vs. Underfitting](../05-how-machines-learn/03-overfitting-vs-underfitting.md)

## The picture

```
   ALL YOUR DATA  (1000 examples)
   ┌──────────────────────────────────────────────────┐
   │////////////////////////////////|                 │
   │////// TRAIN (800) //////////////|   TEST (200)    │
   │////////////////////////////////|                 │
   └──────────────────────────────────────────────────┘
          ▲                                   ▲
          │                                   │
   model sees these,               model NEVER sees these
   adjusts weights on              until the very end —
   them (this is L_train)          this is L_test

   split happens ONCE, before training even starts
```

## The everyday version

- Imagine grading a student using the exact same questions they studied from, answer key included.
- A 100% score would tell you nothing about whether they *learned the subject* — only whether they *memorized those specific questions*.
- To find out if they actually learned something, you must quiz them with questions they've never seen.
- A model is graded the same way: measuring its loss on the data it trained on tells you how well it fit *those* points, not whether it generalizes to new ones.

## Turning the idea into a procedure

- [5.3](../05-how-machines-learn/03-overfitting-vs-underfitting.md) introduced `L_train` and `L_test` and defined the generalization gap as `L_test − L_train`. That lesson assumed you already had two separate pools of data — this lesson is about how you actually get them.
- The **train/test split** is the practical tool: before any training happens, you set aside a chunk of your data (commonly 20%) and lock it away.
- The remaining data (the **training set**) is the only data the model is allowed to adjust its weights on.
- The locked-away data (the **test set**) is only touched once, at the end, to compute `L_test` — an honest measurement of generalization, because the model's weights were never shaped by it.
- If you accidentally let any information from the test set influence training — even indirectly, like using test rows to decide on a preprocessing step — the test score stops being honest. This is called **data leakage**, and it silently inflates how good the model looks.

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model.fit(X_train, y_train)          # weights are shaped only by this
test_loss = model.score(X_test, y_test)   # honest generalization estimate
```

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| the pool the model learns from | `(X_train, y_train)` | weights are fit to minimize loss here |
| the pool the model is judged on | `(X_test, y_test)` | never touched during fitting |
| loss on the learning pool | `L_train` | how well the model fit what it saw |
| loss on the locked-away pool | `L_test` | how well the model generalizes |
| the number you actually care about | `L_test − L_train` | the generalization gap, from [5.3](../05-how-machines-learn/03-overfitting-vs-underfitting.md) |

```
split data  →  fit weights on train  →  evaluate once on test  →  report L_test
   (once)         (many iterations)         (once, at the end)
```

**Check yourself:** Why would computing a model's loss only on its training data give you an overly optimistic picture of how well it works?

**Next:** [10.2 — Accuracy Isn't Enough](02-accuracy-isnt-enough.md)
