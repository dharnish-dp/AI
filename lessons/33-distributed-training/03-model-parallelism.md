# 33.3 — Model Parallelism

**One-sentence idea:** when the model itself is too big for one machine, split the model into pieces across machines instead of splitting the data.

**Builds on:** [33.2 — Data Parallelism](02-data-parallelism.md)

## The picture

```
   DATA PARALLELISM (33.2)                 MODEL PARALLELISM (this lesson)
   ────────────────────────                ───────────────────────────────
   machine 1: [FULL MODEL] ← data slice 1  machine 1: [layers 1-3]  ─┐
   machine 2: [FULL MODEL] ← data slice 2  machine 2: [layers 4-6]  ─┼─▶ one example
   machine 3: [FULL MODEL] ← data slice 3  machine 3: [layers 7-9]  ─┘   flows through
   machine 4: [FULL MODEL] ← data slice 4  machine 4: [layers 10-12]     all of them,
                                                                          in sequence
   same model, different data,             different model-pieces,
   gradients combined at the end            same data flowing through
```

## The everyday version

- Data parallelism was four bakers each with the whole recipe, each baking their own tray.
- Model parallelism is different: the recipe itself is too long for any one baker to hold — so baker 1 does step 1 of the recipe, hands the half-finished dish to baker 2 who does step 2, who hands it to baker 3, and so on.
- Only one dish is being made at a time, passed down an assembly line — but now a dish that no single baker could have made alone gets made at all.
- This is the trade you're making: model parallelism solves "it doesn't fit," not "it's too slow" — by itself, it doesn't give you the every-machine-working-at-once speedup that data parallelism does, because each machine is waiting on the previous one's output before it can start.

## What's shared, what's not — flipped from the last lesson

```
                    shared across ALL machines         different on EACH machine
                    ───────────────────────────         ─────────────────────────
   holds:           the same data example               a different slice of the
                     (it flows through every machine)     model's layers/weights
   passes along:     the output of its layers            —
                     to the next machine
```

- Compare directly to [33.2](02-data-parallelism.md)'s table: there, the model was identical everywhere and the data differed; here, the data is the same example flowing through, and the model pieces differ machine to machine.
- One common split (shown above) puts different *layers* on different machines — machine 1 holds the first few layers, machine 2 the next few, and so on, with each machine's output becoming the next machine's input. Other splits are possible (e.g. splitting a single wide layer's weight matrix across machines instead of splitting by layer), but the core idea is the same: no single machine ever needs to hold all the weights.

## When you'd reach for this over data parallelism

- Use data parallelism (33.2) when the model comfortably fits on one machine but the dataset is too large to process fast enough alone — this is the far more common case.
- Use model parallelism (this lesson) when the model's weights, gradients, and optimizer state — the memory total introduced in [33.1](01-why-one-machine-stops-being-enough.md) — genuinely exceed what one machine's memory can hold, no matter how small a data batch you use.
- In practice, very large models often combine both: the model is split across a group of machines (model parallelism), and that whole group is duplicated and fed different data slices, with several such groups running in parallel (data parallelism) — the two ideas stack rather than compete.

## From words to math

```
   model split into K pieces across K machines:  layers(1..k1) → layers(k1+1..k2) → ... → layers(kK-1+1..end)

   one training step, one example:
     machine 1:  h₁ = layers₁(x)                      → send h₁ to machine 2
     machine 2:  h₂ = layers₂(h₁)                      → send h₂ to machine 3
     ...
     machine K:  ŷ  = layersK(h_{K-1})                 → loss computed here

   gradients then flow backward through the same chain, machine K → machine 1,
   mirroring the forward pass in reverse — each machine only ever needs its
   own slice of the weights to do its part of the forward and backward pass.
```

**Check yourself:** A colleague says "we're out of GPU memory, so let's add more machines and split the data across them." Is this the right fix if the problem is that the model's weights alone don't fit on one machine? Why or why not?

**Next:** Module 33 complete. Continue to Module 34 — The Complete ML System (see [00-course-map.md](../00-course-map.md); not yet rewritten in this format).
