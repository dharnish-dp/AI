# 30.3 — Comparing Runs Fairly

**One-sentence idea:** you can only credit a change in results to a change in one setting if that was the *only* thing that changed between the two runs.

**Builds on:** [30.2 — What to Log for Every Run](02-what-to-log-for-every-run.md)

## The picture

```
   UNFAIR COMPARISON                       FAIR COMPARISON

   run_48: lr=0.01, data=Aug 1             run_48: lr=0.01, data=Aug 1
   run_49: lr=0.05, data=Aug 15            run_50: lr=0.05, data=Aug 1
             │                                       │
             ▼                                       ▼
   two things changed at once —            only lr changed —
   which one caused the different          the difference in L_test
   L_test? IMPOSSIBLE TO SAY                CAN be credited to lr
```

## The everyday version

- Imagine testing whether a new fertilizer helps tomato plants grow — but you also move the test plants to a sunnier spot at the same time.
- The test plants grow taller. Was it the fertilizer, or the sun? You changed two things at once, so the result answers neither question.
- A real experiment changes **one variable** and holds everything else fixed — that's the whole idea behind the word "controlled" in "controlled experiment."
- Comparing two training runs works exactly the same way: the run table from [30.2](02-what-to-log-for-every-run.md) makes every setting visible, and a fair comparison means scanning that table and confirming every column matches except the one you're testing.

## What "everything else fixed" means in practice

- **Same code version** — otherwise a bug fix or a rewritten feature-engineering step could be the real cause of a metric change, not the setting you think you're testing.
- **Same data version** — a newer data snapshot can shift `L_test` for reasons that have nothing to do with your hyperparameters, as flagged in [30.1](01-why-it-worked-on-my-laptop-isnt-enough.md).
- **Same evaluation procedure** — the test set and the way `L_test` is computed (from [10.1](../10-model-evaluation/01-why-you-never-test-on-training-data.md)) must be identical, or you're not measuring the same thing twice.
- **Only the one variable under test differs** — a learning rate sweep should be a column of runs where *only* `learning_rate` changes, row to row.

## Why this matters even when a difference looks big

- A large gap between two runs feels convincing, but "large" doesn't tell you *which* changed setting produced it if several changed together.
- The fix costs nothing extra at logging time — [30.2](02-what-to-log-for-every-run.md) already asks you to record every hyperparameter, code version, and data version — the discipline is entirely in what you compare *afterward*.
- Before trusting any "Run B beat Run A" claim, check the full row for both runs in the tracker: if more than one column differs, the comparison isn't a controlled experiment, and the claim isn't earned yet — rerun with only the intended change and compare again.

## From words to math

| Controlled-experiment concept | Its run-tracking equivalent |
|---|---|
| independent variable (the one thing you deliberately change) | the single hyperparameter, or architecture choice, under test |
| controlled variables (everything else held fixed) | code version, data version, evaluation procedure — every other column in the run table |
| the measured outcome | `L_test` (or whichever metric you're comparing) |
| a confound (an uncontrolled variable that also changed) | any other column that silently differs between the two runs being compared |

```
valid comparison:    run_A and run_B differ in exactly one column  →  difference in L_test is attributable
invalid comparison:  run_A and run_B differ in two or more columns →  difference in L_test is NOT attributable
```

**Check yourself:** Run X used learning_rate=0.01 and got L_test=0.09. Run Y used learning_rate=0.05, a newer data snapshot, and got L_test=0.07. Can you conclude the higher learning rate is better? What would you need to rerun to actually find out?

**Next:** Module 30 complete. Continue to Module 31 — Model Serving (see [00-course-map.md](../00-course-map.md); not yet rewritten in this format).
