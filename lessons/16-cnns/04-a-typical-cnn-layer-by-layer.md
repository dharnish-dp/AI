# 16.4 — A Typical CNN, Layer by Layer

**One-sentence idea:** a CNN is just convolution, then activation, then pooling, repeated a few times, and finally handed to a plain layer to make the actual decision.

**Builds on:** [16.3 — Pooling](03-pooling.md)

## The picture

```
 raw image     conv        activation      pool         conv        activation      pool        flatten     plain layer     decision
 ┌───────┐   filters      "keep only     shrink,      filters       (again)      shrink,       ┌─────┐      (12.2)         ┌───────┐
 │ 🐱     │──▶ slide  ──▶  the signals ──▶ keep    ──▶  slide   ──▶            ──▶ keep     ──▶  │·····│ ──▶  weighted  ──▶ │"cat"  │
 │ photo  │   (16.2)       that fire"     loudest      (16.2)                    loudest         │·····│      sum + bias    │ 0.92  │
 └───────┘                 (12.3)        (16.3)                                 (16.3)           └─────┘      (6.1)        └───────┘

   many small           feature       smaller,          more, higher-        smaller           one long      one number
   feature maps          maps         still-many         level feature       still              vector of     per class
   (edges, colors)                    feature maps        maps                                  numbers
```

## The everyday version

- Think of the whole network as an assembly line with one repeated station, run a few times, followed by a final judge:
  - **Convolution** — a set of small filters each slide across the input, each producing its own feature map, exactly as in [16.2 — Convolution](02-convolution.md).
  - **Activation** — each number in every feature map is passed through a nonlinearity (commonly ReLU: negative numbers become zero, positive numbers pass through unchanged), the same role activation functions play for a plain layer in [12.3 — Why You Need an Activation Function](../12-neural-networks-from-scratch/03-why-you-need-an-activation-function.md). Without this step, stacking convolutions would still collapse into one big linear operation.
  - **Pooling** — shrink each feature map, keeping only the strongest signal in each small region, as in [16.3 — Pooling](03-pooling.md).
- That three-step station is repeated multiple times. Each repetition works on a *smaller* grid than the last (because of pooling) but with *more* filters — early stations detect simple things like edges and colors; later stations, looking at the outputs of earlier stations, can detect more complex combinations like "a rounded shape next to a pointed shape."
- After the last repetition, the remaining small stack of feature maps is **flattened** into one long vector of numbers, and handed to an ordinary plain layer — the same weighted-sum-plus-bias machinery from [6.1 — What a Weight Is](../06-linear-and-logistic-regression/01-what-a-weight-is.md) — which produces the final decision (e.g. one score per possible class).

## Why this order, and why it repeats

- Convolution before activation before pooling isn't arbitrary: convolution detects *where* a pattern shows up, activation keeps only the meaningfully strong responses, and pooling compresses that into a coarser, more position-tolerant summary before the next station looks for bigger patterns built out of it.
- Repeating the station lets the network build a hierarchy: edges → simple shapes → object parts → whole objects, each stage working on the *output* of the previous stage rather than raw pixels.
- The final plain layer exists because, after all that filtering, the decision itself ("is this a cat, a dog, or a bird?") is not a spatial pattern anymore — it's a question of *combining* a handful of high-level detected features, which is exactly what a plain weighted sum in [6.1](../06-linear-and-logistic-regression/01-what-a-weight-is.md) is built to do.

## From words to math

| Stage | Plain English | What changes |
|---|---|---|
| Convolution | slide filters, dot product at every position (16.2) | number of feature maps grows (one per filter); spatial size roughly unchanged |
| Activation | zero out negative responses (12.3) | same shape in and out; adds the nonlinearity that makes stacking useful |
| Pooling | keep the loudest signal per small region (16.3) | spatial size shrinks (e.g. halves each time) |
| repeat | — | run the three stages again, usually with more filters than before |
| Flatten | reshape final small feature-map stack into one vector | turns a 3D stack of numbers into the 1D input a plain layer expects |
| Plain layer | weighted sum + bias per class (6.1) | outputs one score per class — the actual prediction |

**Check yourself:** In your own words, why does a CNN put pooling *after* convolution and activation in each station, rather than pooling the raw image before any filter ever sees it?

**Next:** Module 16 complete. Continue to Module 17 — RNNs and LSTMs (see [00-course-map.md](../00-course-map.md); not yet rewritten in this format).
