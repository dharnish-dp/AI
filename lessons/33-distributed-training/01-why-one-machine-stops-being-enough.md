# 33.1 — Why One Machine Stops Being Enough

**One-sentence idea:** training needs the model's weights and the data both to fit in one machine's memory and to move fast enough through it, and past a certain scale neither is true anymore.

**Builds on:** [32.3 — What to Actually Monitor in Production](../32-ml-monitoring/03-what-to-actually-monitor-in-production.md)

## The picture

```
   ONE MACHINE                              WHAT BREAKS AT SCALE
   ────────────                             ─────────────────────
   ┌───────────────────────┐
   │  memory (e.g. 80 GB)  │
   │  ┌──────────────────┐ │      model weights + gradients + optimizer
   │  │ model weights     │ │  ←   state can add up to MORE than the
   │  │ gradients         │ │      machine's memory — it just won't fit
   │  │ optimizer state   │ │
   │  └──────────────────┘ │
   │                        │
   │  compute (one chip)   │      training data can be billions of
   │  ─────────────────    │  ←   examples — processed one machine at
   │  processes examples   │      a time, "done" arrives after weeks
   │  one batch at a time  │
   └───────────────────────┘
```

## The everyday version

- Think of training as a kitchen: the model's weights are the recipe card, the training data is the pile of ingredients, and the machine is the counter you're working on.
- A small recipe and a small pile of ingredients fit on any counter. Fine.
- But at some point either the recipe itself is too big to lay out on one counter (a giant, multi-page schematic), or the pile of ingredients is so enormous that one cook chopping alone would take months to get through it.
- Distributed training is simply: get more counters (machines), and split the work across them so the kitchen finishes in a reasonable time.

## Two separate ways of "not enough," worth telling apart

- **Not enough memory** — the model itself (its weights, plus the gradients and optimizer bookkeeping needed to update those weights, from [5.1](../05-how-machines-learn/01-what-training-actually-does.md)) is too large to sit in one machine's memory at once. This is common for the large transformer-style models built up through [Module 19-20](../00-course-map.md)'s pretraining lessons — modern language models can have tens of billions of weights.
- **Not enough time** — the model fits fine, but the dataset is so large that looping through it on one machine, one batch at a time, would take weeks or months to finish even one pass.
- These two problems have different fixes, which is exactly what the next two lessons cover: splitting the *data* across machines when the model fits but the dataset is too slow to churn through alone, versus splitting the *model* across machines when the model itself doesn't fit anywhere.

## Why this isn't a hardware nitpick

- The training loop from [5.1](../05-how-machines-learn/01-what-training-actually-does.md) — show a batch, compute loss, compute gradient, nudge every weight — doesn't change conceptually when you add machines.
- What changes is *how much data or model* each machine holds, and *how the machines share results* with each other so they still end up training one coherent model, not several unrelated ones.
- Every distributed training strategy is an answer to one question: given that one machine can't do it all, what do we hand to each machine, and what do the machines need to tell each other to stay in sync?

## From words to math

```
   single machine:     memory needed  = weights + gradients + optimizer state
                        time needed    = (examples in dataset) / (examples per second, one machine)

   distributed training solves EITHER:
     memory needed  > one machine's memory     →  split the MODEL   (lesson 33.3)
     time needed    > acceptable training time  →  split the DATA    (lesson 33.2)
```

**Check yourself:** A model's weights, gradients, and optimizer state together need 90 GB, but your machine only has 80 GB of memory. Is this a "not enough memory" problem or a "not enough time" problem, and which of the next two lessons addresses it?

**Next:** [33.2 — Data Parallelism](02-data-parallelism.md)
