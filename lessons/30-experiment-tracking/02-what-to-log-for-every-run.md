# 30.2 — What to Log for Every Run

**One-sentence idea:** every training attempt ("run") should be recorded as one complete row: exactly what version of code and data went in, every hyperparameter used, and every metric that came out.

**Builds on:** [30.1 — Why "It Worked on My Laptop" Isn't Enough](01-why-it-worked-on-my-laptop-isnt-enough.md)

## The picture

```
   ONE RUN = ONE ROW IN A TABLE

   run_id | code (git hash) | data version | learning_rate | max_depth | L_train | L_test
   ───────┼─────────────────┼──────────────┼───────────────┼───────────┼─────────┼────────
   run_47 |    a3f9c1        |  2026-08-01  |     0.05      |     7     |  0.061  | 0.089
   run_48 |    a3f9c1        |  2026-08-01  |     0.01      |     7     |  0.070  | 0.081
   run_49 |    a3f9c1        |  2026-08-15  |     0.01      |     7     |  0.058  | 0.095

   ▲ same code               ▲ data changed here — compare run_48
     across all three runs     vs run_49 only with this in mind
```

## The everyday version

- Think of a lab notebook for a chemistry experiment: every trial gets its own numbered entry — exact reagents, exact quantities, exact conditions, and exactly what was measured at the end.
- No entry is "mostly written down." A half-recorded trial might as well not exist, because you can't trust conclusions drawn from it.
- A **run** in ML is that lab notebook entry: one attempt at training, with everything about it captured in one place before you move to the next attempt.

## The three things every run must log

- **Code and data version** — which exact version of your training script (a git commit hash) and which exact snapshot of data (tied to the batch/streaming source discussed in [29.3](../29-data-pipelines/03-batch-vs-streaming.md)) produced this run. Without this, "same settings" doesn't mean "same result," because the code or data underneath may have quietly changed.
- **Every hyperparameter** — every knob you set by hand before training started: learning rate (the step size from [3.4 — Gradient Descent](../03-rate-of-change-and-gradients/04-gradient-descent.md)), how many trees, how deep, batch size, and so on. Not "the important ones" — all of them, because you don't always know in advance which one explains a surprising result.
- **The resulting metrics** — the numbers training produced, most importantly `L_train` and `L_test`, the training and test loss introduced in [5.3 — Overfitting vs. Underfitting](../05-how-machines-learn/03-overfitting-vs-underfitting.md) and formalized in [10.1 — Why You Never Test on Training Data](../10-model-evaluation/01-why-you-never-test-on-training-data.md). Logging both — not just `L_test` — is what lets you later spot overfitting in a run you didn't even flag as suspicious at the time.

## Why nothing here is optional

- Skip the code hash, and a great result becomes impossible to get back to once the script changes again.
- Skip a hyperparameter because "it's always 0.9 anyway," and the one time someone changes it, you have no way to know that's what shifted the outcome.
- Skip `L_train`, and you can't tell a run that generalizes well from a run that simply memorized its training set — the gap between the two losses is the tell, from [5.3](../05-how-machines-learn/03-overfitting-vs-underfitting.md).

```python
# the shape of what a tracker records — one call, one complete row
log_run(
    code_version="a3f9c1",
    data_version="2026-08-01",
    hyperparameters={"learning_rate": 0.05, "max_depth": 7},
    metrics={"L_train": 0.061, "L_test": 0.089},
)
```

## From words to math

| Column in the run table | Symbol from earlier lessons | Why it must be logged |
|---|---|---|
| code version | — | ties the run to an exact `f`, the function shape from [1.2](../01-ml-mindset/02-what-is-a-model.md) |
| data version | — | ties the run to exact `(X_train, y_train)`, `(X_test, y_test)` from [10.1](../10-model-evaluation/01-why-you-never-test-on-training-data.md) |
| hyperparameters | e.g. learning rate in [3.4](../03-rate-of-change-and-gradients/04-gradient-descent.md) | fixes every setting `θ`'s search depended on |
| `L_train` | training loss | how well the run fit what it saw |
| `L_test` | test loss | how well the run generalizes — the number that actually matters |

**Check yourself:** Two runs report the same `L_test`, but one logged its code version and the other didn't. If you wanted to reproduce the better-performing one a year from now, which run could you actually rebuild — and why does the missing field matter more than it looks like it should?

**Next:** [30.3 — Comparing Runs Fairly](03-comparing-runs-fairly.md)
