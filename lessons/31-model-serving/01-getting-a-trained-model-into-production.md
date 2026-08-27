# 31.1 — Getting a Trained Model into Production

**One-sentence idea:** serving is building the actual running system that takes a model you've already finished training and answers real prediction requests from real users, reliably, at whatever speed and scale is needed.

**Builds on:** [30.3 — Comparing Runs Fairly](../30-experiment-tracking/03-comparing-runs-fairly.md)

## The picture

```
BEFORE (training, done once)                AFTER (serving, ongoing)
──────────────────────────────              ─────────────────────────────────────

  experiments, tuning,                        real user  ──▶  ┌──────────────┐
  comparing runs (Module 30)                  real user  ──▶  │  the serving │  ──▶  answers
        │                                     real user  ──▶  │  system      │
        ▼                                     ...             └──────────────┘
   one winning θ*                                                    │
        │                                                       loads θ* once,
        └───────────────  hand off  ─────────────────────────▶  reuses it forever
```

## The everyday version

- A chef spends all morning perfecting a recipe: tasting, adjusting salt, trying it twelve different ways. That's training — slow, experimental, done once per dish.
- Once the recipe is locked in, the restaurant still has to actually cook it for every customer who walks in tonight, and every night after. That's serving.
- The recipe itself (the trained model) doesn't change while dinner service is running. What changes is the operational problem: can the kitchen make plates fast enough, for however many customers show up, without anyone waiting too long or a dish coming out wrong?
- A trained model sitting on a data scientist's laptop is the recipe with no restaurant built around it yet — it helps nobody until someone builds the "restaurant": the code and infrastructure that takes a real request in, runs the model, and gets an answer back out.

## What "training" already gave you, and what's left

- [1.4 — Training vs. Inference](../01-ml-mindset/04-training-vs-inference.md) drew the line precisely: training searches over `θ` and produces a fixed `θ*`; inference just computes `ŷ = f(x; θ*)` with `θ*` frozen.
- Module 30 (experiment tracking) is about *choosing* which `θ*` wins, by comparing runs fairly and picking the best one.
- Serving starts exactly where that choice ends: you have one winning `θ*` in hand, and now you need a real system, not a script you ran by hand, that:
  - loads that `θ*` once,
  - accepts new inputs `x` that show up unpredictably, from outside, in whatever format real users send them,
  - runs inference correctly every single time,
  - and does all of this while people are actually depending on it.
- Nothing about the model's math changes here. Everything about the *engineering around it* does — this module is about that engineering, not about training better models.

## From words to math

The shift in what you're optimizing for, going from training to serving:

| | Training (Modules 1-30) | Serving (this module) |
|---|---|---|
| What you're solving for | the best `θ*` | a system that reliably runs `f(x; θ*)` |
| Runs | occasionally, by choice | continuously, on demand from outside |
| Failure if it's slow | you wait longer for results | a real user gets no answer, or a bad one |
| Correctness bar | good enough to beat other runs (Module 30) | must work for every input that arrives, not just test data |
| Who's affected if it breaks | you | anyone using the product right now |

That last row is the real change: training failures cost *you* time; serving failures cost *users* an answer they were depending on. That's why serving has its own set of concerns — speed, reliability, scale — which the rest of this module builds up one at a time.

**Check yourself:** A team finishes training a model and it scores well on held-out data. A teammate says "great, we're done." Why are they wrong, and what work is actually still ahead?

**Next:** [31.2 — Batch vs. Real-Time Inference](02-batch-vs-real-time-inference.md)
