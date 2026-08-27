# 32.1 — Why Models Get Worse Over Time

**One-sentence idea:** a model is trained once on a snapshot of the world, but the world keeps changing after that snapshot is taken, so the model's learned patterns slowly stop matching reality.

**Builds on:** [31.3 — Serving Infrastructure, Just the Basics](../31-model-serving/03-serving-infrastructure-basics.md)

## The picture

```
   TRAINING TIME                          MONTHS LATER, IN PRODUCTION

   ┌─────────────────────┐                ┌─────────────────────┐
   │  snapshot of data    │                │   the real world     │
   │  taken on this day    │                │   keeps moving:       │
   │                       │                │   - prices change      │
   │   model learns        │   time  ──▶    │   - habits change       │
   │   patterns FROZEN     │                │   - new products exist   │
   │   at this instant     │                │   - the economy shifts    │
   └─────────────────────┘                └─────────────────────┘
            │                                        │
            ▼                                        ▼
     weights are fixed                    weights are STILL the same
     the moment training ends             frozen numbers from months ago

   gap between "what the model learned" and "how the world behaves now"
   grows wider every day the model isn't retrained
```

## The everyday version

- Imagine a tour guide who memorized a city's restaurant guide five years ago.
- The guide still recites the same recommendations today — full of confidence, no idea anything changed.
- Meanwhile: half those restaurants have closed, prices have doubled, and three great new places opened that the guide has never heard of.
- The guide isn't malfunctioning. It's simply working from information that stopped being current the day it was memorized — and it has no way of knowing that.
- A deployed model is exactly this guide. Training freezes its "knowledge" (its weights) at one moment. Nothing after that moment updates it, unless a person deliberately retrains it.

## Why this is dangerous specifically for ML

- A traditional program breaks loudly: a bad input throws an error, a bug crashes a service, someone notices immediately.
- A model that has quietly drifted out of date keeps running perfectly. It returns a confident-looking number for every request, with no error, no crash, no red flag.
- The house-price model from [6.1](../06-linear-and-logistic-regression/01-what-a-weight-is.md) still multiplies `sqft × weight` and adds a bias just fine — it just does so using weights that were fit to a housing market that no longer exists.
- The failure is silent by nature: the only way to catch it is to actively look, which is the entire point of monitoring.

## From words to math

- A model is a function `ŷ = f(x; θ)` (the same shape introduced in [1.2](../01-ml-mindset/02-what-is-a-model.md)) where `θ` (the weights) was fit using data collected up to some cutoff time `t₀`.
- That data was itself a sample drawn from a snapshot of the pipeline in [29.1](../29-data-pipelines/01-what-a-data-pipeline-actually-does.md) — a pipeline is what produced the training rows in the first place, and it is still running and producing new rows every day after `t₀`.
- The model's `θ` never changes after training ends — but the process generating real-world `x` and the true relationship it has to the right answer keep evolving for every `t > t₀`.
- The rest of this module is about how to detect, concretely, when the gap between "what `θ` assumes" and "what's actually true now" has grown large enough to matter.

**Check yourself:** A fraud-detection model was trained in January and deployed with no further changes. It's now December, and it hasn't crashed once. Does "no crashes" mean the model is still working well?

**Next:** [32.2 — Data Drift, Intuitively](02-data-drift.md)
