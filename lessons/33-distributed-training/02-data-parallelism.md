# 33.2 — Data Parallelism

**One-sentence idea:** copy the whole model onto several machines, let each machine train on a different slice of data at the same time, then combine their gradients before anyone updates their weights.

**Builds on:** [33.1 — Why One Machine Stops Being Enough](01-why-one-machine-stops-being-enough.md)

## The picture

```
   data slice 1 ──▶ [machine 1: full model copy] ──▶ gradient 1 ─┐
   data slice 2 ──▶ [machine 2: full model copy] ──▶ gradient 2 ─┤
   data slice 3 ──▶ [machine 3: full model copy] ──▶ gradient 3 ─┼──▶ COMBINE
   data slice 4 ──▶ [machine 4: full model copy] ──▶ gradient 4 ─┘   (average)
                                                                        │
                                                                        ▼
                                                          same update applied to
                                                          every machine's copy
                                                          (all copies stay identical)
```

## The everyday version

- Picture four bakers, each with an identical copy of the same recipe, each handed a different tray of dough.
- They all bake their own tray at the same time — that's the speedup: four trays baked in the time it used to take for one.
- But before anyone changes the recipe based on how their tray turned out, the bakers compare notes and agree on one shared adjustment, so all four recipe cards stay identical going forward.
- If they didn't compare notes, each baker would start drifting toward their own personal version of the recipe — four different models, not one.

## Why the gradients get combined, not just the data

- Recall from [3.3](../03-rate-of-change-and-gradients/03-the-gradient.md) that the gradient tells you, for the current weights, which direction reduces the loss.
- Each machine only sees its own slice of data, so each machine's gradient is really an estimate of "which direction reduces loss *on my slice*."
- Averaging those per-machine gradients approximates the gradient you'd have gotten from running the whole combined batch on one machine — which is the number the training loop from [5.1](../05-how-machines-learn/01-what-training-actually-does.md) actually wants.
- Every machine then applies that same averaged gradient to its own copy of the weights. Because they all start identical and all apply the identical update, they stay identical, step after step.

## What's shared, what's not

```
                    shared across ALL machines         different on EACH machine
                    ───────────────────────────         ─────────────────────────
   before update:   model weights (identical copy)      the data batch it sees
   after gradient:  the averaged gradient                its own local gradient
                                                          (before averaging)
   after update:    model weights (identical again)      —
```

- This is the defining trait of data parallelism: same model, different data, one shared gradient at the end of every step.
- The next lesson flips every part of that: different model-pieces, same data flow.

## From words to math

```
   4 machines, each with batch size 32  →  effective batch size = 4 × 32 = 128
                                            (one step now covers 4x the examples)

   machine i computes:   gᵢ = gradient of loss on its own 32 examples
   combine step:          ḡ = (g₁ + g₂ + g₃ + g₄) / 4
   every machine applies: θ ← θ − η ḡ                (same update as in 5.1, using ḡ)
```

Because every machine starts each step with the same `θ` and applies the same `ḡ`, all copies of `θ` remain bit-for-bit identical across machines — no machine ever drifts ahead of the others.

**Check yourself:** If you double the number of machines in a data-parallel setup, what doubles — the size of the model each machine holds, or the amount of data processed per step — and why doesn't the other one change?

**Next:** [33.3 — Model Parallelism](03-model-parallelism.md)
