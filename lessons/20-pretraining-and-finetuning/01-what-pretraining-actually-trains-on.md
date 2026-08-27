# 20.1 — What Pretraining Actually Trains On

**One-sentence idea:** pretraining teaches a model on a giant pile of ordinary text by having it repeatedly guess a missing piece of that same text, so no human ever has to write a single label.

**Builds on:** [19.3 — Why Transformers Scale Better Than RNNs](../19-transformers/03-why-transformers-scale-better-than-rnns.md)

## The picture

```
   ORDINARY TEXT, NO LABELS ATTACHED BY ANY HUMAN
   ────────────────────────────────────────────────
   "the cat sat on the mat and fell asleep"

   TURN IT INTO A SUPERVISED PROBLEM, FOR FREE:

   input                          label (just the next word!)
   ─────────────────────────────  ──────────────────────────
   "the"                       →  "cat"
   "the cat"                   →  "sat"
   "the cat sat"                →  "on"
   "the cat sat on"             →  "the"
   "the cat sat on the"         →  "mat"
   "the cat sat on the mat"     →  "and"
   ...

   repeat this trick across billions of sentences
   from books, articles, code, websites
                    │
                    ▼
        weights slowly absorb grammar, facts,
        style, common patterns — nobody typed
        any of that in as an "answer key"
```

## The everyday version

- Imagine handing someone every book in a library and one instruction: *after reading each sentence so far, guess the next word before you're allowed to see it.*
- You don't need to grade them against some separate answer sheet — the "correct answer" is just sitting right there in the very next word of the book they're already reading.
- Do this over enough books and the guesser starts to pick up grammar (nouns tend to follow "the"), facts (Paris tends to follow "capital of France"), and style (formal text sounds different from a text message) — not because anyone taught those things directly, but because guessing well *requires* implicitly learning them.
- This is **pretraining**: training on a self-generated task where the text supplies its own labels.

## Why this is different from labeled supervised learning

- In [1.3 — Types of Learning](../01-ml-mindset/03-types-of-learning.md), supervised learning meant every example came with an answer a *human* attached — "this email really is spam," "this house really sold for $320,000."
- Pretraining is still technically supervised in form — every input has a matching label the model tries to match — but the label is manufactured automatically from the raw text itself. No person sat down and labeled "cat" as the correct next word; it's simply what's already there in the sentence.
- This is why pretraining can use *unlabeled* text scraped from books and websites at a scale ordinary supervised learning never could — there's no labeling bottleneck, because the data labels itself.
- The task name for this self-supplied guessing game is **next-token prediction** (or, for some models, filling in a *missing* word in the middle of a sentence rather than only the end — same trick, different blank).

## From words to math

The next-token task, in the same "loss" language as the rest of this course:

| Plain English | Symbol | Meaning |
|---|---|---|
| the text seen so far | `x` | everything up to the current position |
| the actual next word in the real text | `y` | supplied automatically by the text — no human needed |
| the model's predicted probability for each possible next word | `ŷ = f(x; θ)` | same shape as [1.2 — What Is a Model](../01-ml-mindset/02-what-is-a-model.md) |
| how wrong the guess was | `L(ŷ, y)` | the loss — see [4.4 — What a Loss Function Measures](../04-probability-and-statistics/04-what-a-loss-function-measures.md) |
| turning the knobs to shrink that loss | gradient descent | see [5.1 — What Training Actually Does](../05-how-machines-learn/01-what-training-actually-does.md) |

```
loss for one step  =  L( f(x; θ),  actual_next_word )

repeated over every position, in every sentence,
across the entire training corpus
```

Nothing here is a new kind of math — it's the exact same "compare a guess to the truth, then nudge the knobs" loop from Module 5. The only new idea is *where the truth comes from*: it's mined directly out of ordinary text instead of being written by a human labeler.

**Check yourself:** A model is shown the text "she opened the front" and asked to predict the next word. Where does the "correct" label for this example come from, and who had to write it down by hand?

**Next:** [20.2 — Transfer Learning](02-transfer-learning.md)
