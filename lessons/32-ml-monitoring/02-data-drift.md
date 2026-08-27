# 32.2 — Data Drift, Intuitively

**One-sentence idea:** data drift is when the distribution of the live data flowing into a model has shifted away from the distribution the model was originally trained on.

**Builds on:** [32.1 — Why Models Get Worse Over Time](01-why-models-get-worse-over-time.md)

## The picture

```
   TRAINING TIME: live data still matches training data

        training dist.
             ___
           /     \
     _____/       \_____        ← live data (today) falls right under
                                    the same hump — good overlap

   MONTHS LATER: the live data has drifted away

        training dist.              live dist. (now)
             ___                          ___
           /     \                      /     \
     _____/       \_____          _____/       \_____
     ▲                                              ▲
     model was trained                  today's inputs mostly land
     to expect values HERE               way over HERE instead

   little to no overlap left → model is being asked questions
   shaped nothing like the ones it learned to answer
```

## The everyday version

- Recall the height distribution from [4.3](../04-probability-and-statistics/03-distributions.md): a hump centered on the average, tapering off at the extremes.
- Now imagine a model trained on customer ages that mostly clustered between 25 and 45.
- A year later, a marketing campaign brings in a wave of customers aged 60-75. The *shape* of the incoming age data has moved — the hump has shifted to a different part of the number line.
- Nothing about the model changed. Nothing crashed. But the inputs it's now being asked to handle look like almost none of the examples it ever trained on.
- That shift in the shape of the incoming data — not the model, not the labels, just the raw inputs — is data drift.

## Drift is about the inputs, not whether the model is "right"

- Data drift only compares two piles of `x` values: the pile the model trained on, and the pile it's seeing right now. It never even looks at whether predictions are correct.
- This matters because drift can happen for reasons that have nothing to do with the model being broken: a new customer segment, a seasonal swing, a new sensor coming online with slightly different calibration, an upstream system changing units.
- It also means drift is detectable immediately, before a single new correct-answer label ever comes in — which makes it an early-warning signal rather than proof of a problem.
- A model *can* keep performing fine even with some drift, and it *can* quietly fail with barely any measurable drift (a topic the next lesson picks up). Drift on its own is a signal to look closer, not automatic proof of trouble.

## From words to math

- Every distribution has a shape — described, as in [4.3](../04-probability-and-statistics/03-distributions.md), by where its mass sits and how spread out it is.
- Call the shape of the feature values the model trained on `P` (the reference distribution), and the shape of this week's incoming feature values `Q` (the current distribution).
- Data drift, stated precisely: `Q` no longer looks like `P` — the live distribution of an input feature has moved away from the training-time distribution of that same feature.
- The two humps in the picture above are literally `P` and `Q` for one feature, drawn to overlap heavily at training time and drawn drifting apart later. Measuring exactly *how much* `Q` has moved away from `P` — turning "the humps look different" into an actual number — is what the next lesson uses to decide when drift is worth an alert.

**Check yourself:** A model was trained on transaction amounts that were almost all under $500. This month, a new corporate client starts sending transactions of $50,000+. Is this data drift, and does it alone tell you the model's predictions are now wrong?

**Next:** [32.3 — What to Actually Monitor in Production](03-what-to-actually-monitor-in-production.md)
