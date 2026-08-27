# 21.3 — How Embeddings Get Learned

**One-sentence idea:** embeddings aren't hand-labeled — they're ordinary weights that gradient descent nudges into place while a model learns some other task, like predicting a missing word.

**Builds on:** [21.2 — Similar Meaning Equals Nearby Vectors](02-similar-meaning-equals-nearby-vectors.md)

## The picture

```
   training sentence:  "the cat sat on the ___"
                                              ▲
                                     model must guess: "mat"

   model's guess is wrong at first  ──▶  loss is high
                                              │
                                    gradient descent adjusts EVERY
                                    weight that contributed to the
                                    guess, including the embedding
                                    row for "cat", "sat", "the"...
                                              │
                                              ▼
   repeat over millions of sentences ──▶  words that get used in
                                           similar spots drift toward
                                           similar vectors
```

## The everyday version

- Nobody sits down and assigns "cat" the number `0.91` in position one. That would require knowing, in advance, what every one of the hundreds of numbers *should* mean — which no one does.
- Instead, the embedding table starts out as pure random numbers — no structure, no meaning, just noise.
- The model is then given a task it can be graded on, most classically: *look at a sentence with one word hidden, and guess the missing word.* This is a task with a clear right answer, so it produces a loss, exactly like the loss from [5.3 — Overfitting vs. Underfitting](../05-how-machines-learn/03-overfitting-vs-underfitting.md).
- Gradient descent — from [3.4 — Gradient Descent, Step by Step](../03-rate-of-change-and-gradients/04-gradient-descent.md) — then nudges *every* weight that contributed to the wrong guess a little closer to right. The embedding table's numbers are weights just like any other, so they get nudged too.
- Do this over millions of sentences, and a pattern falls out on its own: words that tend to fill the same kind of blank — `cat` and `dog` both show up before "sat," "ran," "barked" — get pushed toward similar vectors, because similar vectors make similar predictions, and similar predictions are what the training data keeps rewarding.

## The embedding table is just a side effect

- The task the model was actually trained on ("guess the missing word") isn't usually the point — nobody deploys a model to fill in blanks in Wikipedia sentences.
- The embedding table is a *byproduct*: a useful table of vectors that happened to fall out while the model chased a different, easier-to-grade goal.
- This is the same relationship covered in [20.2 — Transfer Learning](../20-pretraining-and-finetuning/02-transfer-learning.md): a model trained on one task ends up holding reusable knowledge that other tasks can borrow. Here, the "reusable knowledge" is the embedding table itself, which then gets used as the first layer of many other models — a translator, a search engine, a chatbot — without retraining it from scratch.
- Newer embeddings (used inside large language models) are trained the same fundamental way — adjusted by gradient descent to reduce some loss — just with bigger models, more context, and cleverer training tasks than "guess the blank."

## Why this explains the geometry from lesson 21.2

- Nothing in the training process ever says "put `king` near `queen`."
- It falls out purely from the objective: words that behave alike in real sentences get pushed, gradient step by gradient step, toward vectors that make alike predictions — and vectors that make alike predictions are, almost by definition, vectors that point in similar directions.
- "Similar meaning → nearby vectors" isn't a rule that was programmed in. It's the geometric fingerprint left behind by millions of small corrections, each one identical in kind to the weight update from [3.4](../03-rate-of-change-and-gradients/04-gradient-descent.md).

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| the embedding table, before training | `E₀` | random numbers, no structure |
| the loss on one training example | `L` | how wrong the model's guess was, as in [5.3](../05-how-machines-learn/03-overfitting-vs-underfitting.md) |
| how much nudging one embedding entry changes the loss | `∂L / ∂E[i]` | the gradient with respect to word `i`'s vector — from [3.3 — The Gradient](../03-rate-of-change-and-gradients/03-the-gradient.md) |
| the update rule | `E[i] ← E[i] − η · ∂L/∂E[i]` | same update rule as any other weight in [3.4](../03-rate-of-change-and-gradients/04-gradient-descent.md), applied one row at a time |

Every word that appears in a training sentence gets its row of `E` updated a tiny bit that step — exactly the mechanism from [3.4](../03-rate-of-change-and-gradients/04-gradient-descent.md), just applied to thousands of rows of a table instead of a handful of standalone weights.

**Check yourself:** If two words almost always appear in the same kinds of sentences (say, "couch" and "sofa"), what does gradient descent's update rule predict will happen to their vectors over many training steps, and why?

**Next:** Module 21 complete. Continue to Module 22 — LLM APIs (see [00-course-map.md](../00-course-map.md); not yet rewritten in this format).
