# 19.2 — Inside One Transformer Block

**One-sentence idea:** a transformer block is just self-attention followed by a plain feed-forward layer, both wrapped so the block's input is never lost, and a full transformer is many of these blocks stacked back to back.

**Builds on:** [19.1 — Self-Attention on a Whole Sentence](01-self-attention-on-a-whole-sentence.md)

## The picture

```
   INPUT (each word's vector, whole sentence at once)
     │
     ▼
   ┌─────────────────────────┐
   │   SELF-ATTENTION        │   ← every word gathers context from
   │   (multiple heads,      │      every other word (lesson 19.1)
   │    run in parallel)     │
   └─────────────────────────┘
     │
     ▼
   ADD (blend with the original input, so nothing is thrown away)
     │
     ▼
   ┌─────────────────────────┐
   │   FEED-FORWARD LAYER    │   ← plain layer from Module 12,
   │   (same layer, applied  │      applied to each word separately
   │    to each word alone)  │
   └─────────────────────────┘
     │
     ▼
   ADD (blend with the block's input again)
     │
     ▼
   OUTPUT ──► feed into the NEXT identical block, repeat N times
```

## The everyday version

- Think of one block as two rounds of work on a group project:
  - **Round 1 — "compare notes":** every word looks around at the other words and updates its own understanding based on what's relevant (self-attention, lesson 19.1).
  - **Round 2 — "think it over alone":** each word, now holding richer context, processes that information on its own — no more looking at other words. This is exactly the feed-forward layer you already met in [12.2 — Stacking Neurons Into Layers](../12-neural-networks-from-scratch/02-stacking-neurons-into-layers.md): a plain layer of neurons with an activation function ([12.3](../12-neural-networks-from-scratch/03-why-you-need-an-activation-function.md)), run separately on each word's vector.
- The "ADD" steps are a safety net: instead of replacing a word's vector with the attention (or feed-forward) output, the block adds the output *on top of* the input. That way, if a layer learns nothing useful yet, the original information still passes through untouched — the model can only improve from there, never lose ground.
- A full transformer is not one block — it's this same block, with its own trainable weights, repeated many times (GPT-style models stack dozens of them). Each repetition lets words refine their understanding of context a little further.

## What "multiple heads" means

- One attention lookup can only learn one kind of relationship at a time (e.g., "which word does this pronoun refer to").
- A sentence has many kinds of relationships at once — pronoun reference, subject-verb agreement, which adjective modifies which noun, and so on.
- **Multi-head attention** runs several smaller attention lookups side by side, in parallel, each with its own learned query/key/value weights — so each head is free to specialize in a different kind of relationship.
- The heads' outputs are then combined (concatenated and passed through one more small learned layer) back into a single vector per word before moving on to the feed-forward layer.
- You don't need the head-by-head math to understand the architecture: the important idea is "run several independent attention lookups in parallel, then merge them" — more like consulting several specialists at once than replacing the mechanism from lesson 19.1.

## From words to math

| Plain English | Symbol |
|---|---|
| self-attention output, blended with the block's input | `x₁ = x + SelfAttention(x)` |
| feed-forward layer, applied per word, blended with `x₁` | `x₂ = x₁ + FeedForward(x₁)` |
| one full block | `Block(x) = x₂` |
| several attention lookups run side by side | `MultiHead(x) = combine(head₁(x), head₂(x), ..., head_h(x))` |
| full transformer | `Block(Block(...Block(x)...))`, N times |

```
   x  →  [SelfAttention]  →  (+x)  →  [FeedForward]  →  (+x₁)  →  next block
                ▲                          ▲
         multiple heads,            plain layer from
         run in parallel            Module 12, per word
```

**Check yourself:** If the feed-forward layer inside a transformer block processes each word's vector completely independently of the other words, which sub-layer in the block is actually responsible for letting information move *between* words?

**Next:** [19.3 — Why Transformers Scale Better Than RNNs](03-why-transformers-scale-better-than-rnns.md)
