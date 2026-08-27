# 30.1 — Why "It Worked on My Laptop" Isn't Enough

**One-sentence idea:** every training run is the product of many choices, and if you don't record exactly which choices you made, you can't reproduce the result, compare it fairly, or explain it later.

**Builds on:** [29.3 — Batch vs. Streaming](../29-data-pipelines/03-batch-vs-streaming.md)

## The picture

```
   what actually produced this model:

   ┌───────────────┐  ┌──────────────────┐  ┌──────────────────┐
   │  data version  │  │  hyperparameters │  │  model shape /   │
   │  (which rows,  │  │  (learning rate, │  │  architecture    │
   │   which day's  │  │   depth, batch   │  │  (linear? tree?  │
   │   snapshot)    │  │   size, ...)     │  │   how many       │
   │                │  │                  │  │   layers?)       │
   └───────┬────────┘  └────────┬─────────┘  └────────┬─────────┘
           │                    │                     │
           └────────────────────┼─────────────────────┘
                                 ▼
                     ┌──────────────────────┐
                     │   train the model    │
                     └──────────┬───────────┘
                                 ▼
                          "AUC = 0.91"

   if any box above wasn't written down, this arrow can't be redrawn —
   the number is stranded, disconnected from what made it happen
```

## The everyday version

- Imagine a chef who tastes a dish and says "add a bit more salt, a splash more lemon, cook two minutes longer" — but never writes any of it down.
- The dish is great tonight. Next week, someone asks for it again. The chef *remembers roughly* — but "roughly" is not "exactly," and the second dish tastes different.
- Training a model (the function-with-knobs idea from [1.2](../01-ml-mindset/02-what-is-a-model.md)) is the same kind of recipe: a data version, a set of hyperparameters like the learning rate from [3.4 — Gradient Descent](../03-rate-of-change-and-gradients/04-gradient-descent.md), and a choice of model architecture all combine to produce one specific result.
- Change any one ingredient and you get a different dish — but if you didn't write down the original ingredients, you'll never know which change mattered, or how to get back to the version that worked.

## Three things you lose without a record

- **Reproducibility** — you can't retrain the exact model that produced a result you liked. Six months from now, "I think the learning rate was 0.01, or maybe 0.001" is not an answer.
- **Fair comparison** — you can't tell whether Run B beat Run A because of a real improvement or because Run B quietly used a newer data snapshot. (Module 30.3 goes deeper on this.)
- **Explanation** — if a model in production starts behaving oddly, you can't trace it back to what was fed into it and how it was built, so you can't debug it or defend it to anyone asking "why does it do that?"

## From words to math

The pattern is always the same shape: a fixed set of inputs goes in, training happens, one outcome comes out. An **experiment tracker** is simply a tool that writes down the inputs and the outcome together, every single time, so the connection between them is never lost.

| What produced the result | What experiment tracking captures |
|---|---|
| data version | which snapshot/rows were used to train |
| hyperparameters | learning rate, depth, batch size, every tunable setting |
| model architecture | which function shape (`f` from [1.2](../01-ml-mindset/02-what-is-a-model.md)) |
| the result | the metrics the run produced |

Without this record, a result is just a number floating with no thread back to its cause. The next lesson defines exactly what to record so that thread is never broken.

**Check yourself:** A colleague says "I got 94% accuracy last month with the random forest, I just don't remember the settings." Why is this claim, on its own, useless to you?

**Next:** [30.2 — What to Log for Every Run](02-what-to-log-for-every-run.md)
