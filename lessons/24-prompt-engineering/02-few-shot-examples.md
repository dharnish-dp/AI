# 24.2 — Few-Shot Examples

**One-sentence idea:** putting a few example input/output pairs inside the prompt itself — "showing instead of telling" — shifts the model's next-token probabilities toward continuing that same pattern, with no training and no weight changes involved at all.

**Builds on:** [24.1 — What a Prompt Actually Controls](01-what-a-prompt-actually-controls.md)

## The picture

```
   ZERO-SHOT prompt                        FEW-SHOT prompt
   ─────────────────                       ────────────────────────────────
   "Classify this ticket:                  "Ticket: 'package never arrived'
    'I was charged twice'                    Category: shipping_delay

    Category:"                              Ticket: 'stopped working day 3'
                                              Category: product_defect

                                              Ticket: 'I was charged twice'
                                              Category:"

   model has only a description        model has description + 2 worked
   of the task to go on                examples of the exact pattern to
                                        continue

   P(next token | description)   ──▶   P(next token | description + examples)
                                              sharper, more consistent
```

## The everyday version

- Telling someone "sort these into piles by category" is vague — everyone's idea of a category is a little different.
- Showing them two piles already sorted, then handing them the next item, is unambiguous — they just continue the pattern they can see.
- Few-shot prompting is the "show them two piles" version: you put a handful of correct input → output pairs directly in the text, then ask for one more.
- The model doesn't need the task *described* well when it can see the task *done* correctly a few times — the examples themselves are the specification.

## Why this is supervised learning's idea, borrowed at inference time

- [1.3 — Types of Learning](../01-ml-mindset/03-types-of-learning.md) defined supervised learning as: every example comes with the correct answer attached, and the model gets closer to those answers.
- Few-shot examples are literally `(x, y)` pairs — input and true answer — the same shape as a supervised training set.
- **The critical difference:** in real supervised training (and in finetuning, from [Module 20](../20-pretraining-and-finetuning/03-finetuning-vs-pretraining-from-scratch.md)), those pairs are used to *adjust θ* — gradient steps change the weights, permanently, before the model ever sees a new input.
- In few-shot prompting, those pairs just sit in the prompt text as extra conditioning. `θ*` never moves. Once the conversation ends, the model has "forgotten" the examples completely — because it never actually learned them, in the training sense. It only ever *read* them, once, as part of one input.

```
finetuning:      (x, y) pairs  ──▶  gradient updates  ──▶  θ changes permanently
few-shot prompt: (x, y) pairs  ──▶  concatenated into the prompt text ──▶  θ unchanged
```

## From words to math

Using the conditional-probability shape from [24.1](01-what-a-prompt-actually-controls.md):

```
zero-shot:  P(category | "classify this ticket: <new ticket>")

few-shot:   P(category | <example 1>, <example 2>, "classify this ticket: <new ticket>")
```

The examples become part of the conditioning text. Because the model was trained on huge amounts of text where a repeated pattern (like a list of examples followed by one more blank to fill in) is usually continued consistently, adding those examples pushes probability mass toward outputs that match the examples' format and category boundaries — without any `θ` ever being touched.

**Check yourself:** Someone finetunes a model overnight on 500 labeled tickets, and separately, someone else puts 3 labeled tickets straight into a prompt with no finetuning. Which one changed the model's weights, and which one only changed what the model was conditioned on for a single request?

**Next:** [24.3 — System Prompts vs. User Prompts](03-system-prompts-vs-user-prompts.md)
