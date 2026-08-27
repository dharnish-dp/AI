# 21.1 — Turning Words Into Vectors

**One-sentence idea:** an embedding is a list of numbers, learned by a model, that stands in for a word.

**Builds on:** [20.3 — Finetuning vs. Pretraining From Scratch](../20-pretraining-and-finetuning/03-finetuning-vs-pretraining-from-scratch.md)

## The picture

```
   "cat"    ──▶  [ 0.91,  -0.22,  0.44, ...,  0.10 ]    ◀── 300 numbers
   "dog"    ──▶  [ 0.88,  -0.19,  0.41, ...,  0.07 ]    ◀── 300 numbers
   "banana" ──▶  [-0.31,   0.85, -0.02, ...,  0.63 ]    ◀── 300 numbers

   word (a symbol)  ──▶  lookup table  ──▶  vector (a point in space)
                         (learned by
                          training, not
                          typed in by hand)
```

## The everyday version

- A computer can't multiply, add, or compare the *word* "cat" directly — words aren't numbers.
- So before any word reaches a model's math, it gets swapped for a vector: a fixed-length list of numbers, exactly like the house vector `[1500, 3, 15]` from [2.1 — What Is a Vector](../02-vectors-and-matrices/01-what-is-a-vector.md).
- The difference from that house example: nobody decided what each of these numbers *means*. There's no "number 1 = how furry" column. The numbers are whatever a training process settled on.
- Think of it like a seating chart at a huge conference, arranged automatically so that people who talk to each other most end up sitting closest. No one hand-picked the seats — the arrangement is the byproduct of who interacts with whom.

## Why "hundreds of numbers" and not 3 or 4

- A house needed only 3 numbers because "sqft, bedrooms, age" fully captured what mattered for price.
- A word carries far more — topic, tone, part of speech, formality, which other words it tends to appear near — and no one knows in advance which handful of properties would capture all of that.
- So instead of hand-picking a small number of meaningful columns, the model is given room (typically 100 to a few thousand numbers per word) and left to discover, through training, which patterns are worth encoding in that space.
- This vector is called the word's **embedding** — the word has been "embedded" into a vector space.

## Learned, not designed

- Compare this to the house-price weights in [6.1 — What a Weight Is](../06-linear-and-logistic-regression/01-what-a-weight-is.md): those weights were also just numbers, adjusted during training rather than chosen by a human.
- Word embeddings are exactly that same kind of trainable number — there's a whole table of them (one row per word in the vocabulary), and every entry in that table is a weight the model is free to adjust.
- The next lesson covers what makes a *good* set of embeddings, and the lesson after that covers how training actually settles on those numbers.

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| the vocabulary — every distinct word/token the model knows | size `V` | e.g. `V = 50,000` |
| how many numbers describe each word | dimension `d` | e.g. `d = 300` |
| the embedding table | `E`, shape `V × d` | one row per word, `d` numbers per row |
| the embedding of word `i` | `E[i] ∈ ℝᵃ` | row `i` of the table — a vector, same notation as [2.1](../02-vectors-and-matrices/01-what-is-a-vector.md) |

Looking up a word's embedding is just reading off one row of a big table — `E["cat"]` returns a `d`-numbered vector, the same shape every other word's vector has, so any two words can be compared or combined using ordinary vector math.

**Check yourself:** If a vocabulary has 50,000 words and each embedding has 300 numbers, how many total trainable numbers live in the embedding table alone?

**Next:** [21.2 — Similar Meaning Equals Nearby Vectors](02-similar-meaning-equals-nearby-vectors.md)
