# 17.1 — Why Sequences Need Memory

**One-sentence idea:** order matters in language, audio, and time series, but a regular layer that looks at all its inputs at once has no built-in way to know what came before what.

**Builds on:** [16.4 — A Typical CNN, Layer by Layer](../16-cnns/04-a-typical-cnn-layer-by-layer.md)

## The picture

```
   A NORMAL LAYER (Module 12) — sees everything at once, no notion of "before/after"

      [x1, x2, x3]  ──▶  layer  ──▶  output        same 3 numbers, shuffled order
      [x3, x2, x1]  ──▶  layer  ──▶  output   ←     gives a DIFFERENT output only if
                                                     you literally rewire which input
                                                     goes into which slot — the layer
                                                     itself has no idea "x1 came first"

   WHAT A SEQUENCE ACTUALLY NEEDS — order baked into the meaning itself

      "the cat sat on the mat"   →  one meaning
      "the mat sat on the cat"   →  same words, opposite meaning

      and the sequence can be 5 words long, or 5,000 — a CNN's fixed-size
      filter and a plain layer's fixed number of input slots can't stretch
      to fit both
```

## The everyday version

- A CNN (Module 16) is built to exploit **spatial** structure: a cat's ear looks like a cat's ear whether it's in the top-left or bottom-right of the photo, so a filter can slide around and reuse the same weights everywhere.
- A sequence has a different kind of structure: **temporal** order. Word 3 depends on word 2, which depends on word 1 — not because they're spatially near each other, but because they happened in a specific order in time.
- Sliding a CNN filter over a sentence doesn't fix this: a filter still just looks at a fixed-size window and has no sense of "everything I've read so far," only "the last few words in front of me right now."
- Two more problems pile on top of order:
  - **Variable length.** "Hi" and a 500-word paragraph are both valid sentences. A plain layer (Module 12) has a fixed number of input slots — it can't be built for both.
  - **Long-range context.** The word "it" ten sentences later might refer to something mentioned once, early on. Something needs to carry that fact forward.

## What's actually needed

- A mechanism that processes a sequence **one piece at a time**, left to right (or right to left), the way a person reads a sentence one word at a time rather than seeing the whole page at once.
- A way to **carry forward a summary** of everything seen so far, so that by the time the model reaches word 50, it still has some trace of word 1.
- The same processing step **reused at every position** — one set of weights, applied again and again, rather than a different set of weights for "the first word," "the second word," and so on (which would break the moment a sequence had a different length).

This reused-step-plus-running-summary idea is exactly what a **recurrent neural network (RNN)** is — the next lesson builds it directly.

## From words to math

| Plain layer (Module 12) | Sequence model (this module) |
|---|---|
| sees all inputs `x1, x2, ..., xn` simultaneously | sees one input `xt` at a time, in order |
| fixed number of input slots | works for any sequence length `n` |
| no memory between inputs | carries a summary forward from step to step |
| one set of weights for the one-shot input | the *same* weights reused at every time step |

**Check yourself:** Why can't you just feed a 500-word sentence into the plain feedforward network from Module 12 the same way you'd feed it a 5-word sentence?

**Next:** [17.2 — The RNN Hidden State](02-the-rnn-hidden-state.md)
