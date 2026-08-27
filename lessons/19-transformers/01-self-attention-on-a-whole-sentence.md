# 19.1 — Self-Attention on a Whole Sentence

**One-sentence idea:** self-attention lets every word in a sentence look at every other word *at the same time* and decide how much to borrow from each, instead of reading the sentence one word at a time like an RNN does.

**Builds on:** [18.3 — Attention Weights](../18-attention-mechanism/03-attention-weights.md)

## The picture

```
   sentence:  "The  animal  didn't  cross  the  street  because  it  was  tired"

   RNN (Module 17): must process left to right, one step at a time
   The → animal → didn't → cross → the → street → because → it → was → tired
    step1   step2   step3   step4   ...                    step8 needs steps 1-7 first

   SELF-ATTENTION: every word attends to every other word AT ONCE

        The  animal  didn't  cross  the  street  because  it   was  tired
   it    ░    ▓▓▓▓     ░       ░     ░     ░        ░     ▓▓    ░     ░
         (word "it" mostly attends to "animal" — that's what it refers to)

   all 10 words compute their attention over all 10 words in ONE parallel step,
   not 10 sequential steps
```

## The everyday version

- Recall from [18.2 — Query, Key, Value](../18-attention-mechanism/02-query-key-value.md): each word turns itself into a query ("what am I looking for"), a key ("what do I offer"), and a value ("the content I'd hand over").
- In self-attention, the query, key, *and* value all come from the **same sentence** — every word queries every other word in that same sentence, including itself.
- Take "The animal didn't cross the street because **it** was tired." To know what "it" means, you scan back over the whole sentence and land on "animal" — not "street." Self-attention *is* that scan, done mathematically: "it" produces a query, every other word produces a key, and the match between "it"'s query and "animal"'s key produces a high attention weight (from [18.3 — Attention Weights](../18-attention-mechanism/03-attention-weights.md)'s softmax step).
- The RNN from [17.2 — The RNN Hidden State](../17-rnns-and-lstms/02-the-rnn-hidden-state.md) would have to carry "animal" forward inside its hidden state through every step from "animal" to "it," hoping it doesn't get diluted or forgotten along the way — the exact fragility covered in [17.3 — The Vanishing Gradient Problem](../17-rnns-and-lstms/03-the-vanishing-gradient-problem.md).
- Self-attention skips the relay race entirely: "it" reaches directly back to "animal" in a single hop, no matter how many words sit in between.

## What's genuinely new here

- Module 18 introduced query/key/value for one query looking up a set of values (e.g., a single word looking things up in a memory).
- This lesson's new idea: run that *same* lookup for **every word in the sentence, simultaneously**, with the sentence acting as its own memory. Every word is a query, and every word is also a key and a value.
- Concretely: with `n` words, you compute an `n × n` grid of attention weights — one row per word, showing how much that word attends to every other word (the shaded grid in the picture above is one row of that grid).

## From words to math

| Plain English | Symbol |
|---|---|
| every word's query, stacked into a matrix | `Q ∈ ℝ^(n×d)` — n words, d dimensions each |
| every word's key, stacked into a matrix | `K ∈ ℝ^(n×d)` |
| every word's value, stacked into a matrix | `V ∈ ℝ^(n×d)` |
| all query-key matches, for all words at once | `scores = QKᵀ ∈ ℝ^(n×n)` |
| turn each row of scores into a probability distribution | `weights = softmax(scores)` (row-wise, per [18.3](../18-attention-mechanism/03-attention-weights.md)) |
| blend the values using those weights | `output = weights · V ∈ ℝ^(n×d)` |

```
   self-attention(sentence) = softmax(QKᵀ) · V

   Q, K, V are all derived from the SAME n words —
   this is what makes it "self" attention, not attention
   over some separate external memory.
```

The whole thing is one chain of matrix multiplications — exactly the matrix multiply from [2.4](../02-vectors-and-matrices/04-matrix-multiplication.md), computing all `n` rows' worth of lookups in a single shot rather than looping over words.

**Check yourself:** In the sentence "The trophy didn't fit in the suitcase because it was too big," which earlier word should "it" attend to most strongly, and why is that a single-hop lookup in self-attention but a multi-step relay in an RNN?

**Next:** [19.2 — Inside One Transformer Block](02-inside-one-transformer-block.md)
