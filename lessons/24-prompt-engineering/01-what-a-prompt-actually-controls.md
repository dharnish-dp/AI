# 24.1 — What a Prompt Actually Controls

**One-sentence idea:** a prompt doesn't "instruct" a model the way code instructs a computer — it's the text that shapes which next words the model finds most probable, and it's the only thing you get to change once the model is built.

**Builds on:** [23.3 — When You Actually Need a Vector Database](../23-vector-databases/03-when-you-actually-need-a-vector-database.md)

## The picture

```
   BEFORE the model exists           AFTER the model exists (inference)
   ──────────────────────            ──────────────────────────────────

   billions of examples              θ* is frozen — you cannot touch it
          │                                     │
          ▼                                     ▼
   ┌──────────────┐                    ┌──────────────────┐
   │   training   │ ──▶ θ*             │   your prompt     │
   │ (adjusts θ)  │                    │  (the only lever) │
   └──────────────┘                    └──────────────────┘
                                                 │
                                                 ▼
                                      shifts P(next token | prompt)
                                                 │
                                                 ▼
                                        the words that come out
```

## The everyday version

- Imagine θ* — the trained model — as a piano that's already been built and tuned. You can't rewire its strings mid-performance.
- What you *can* do is choose what music to put in front of it. A prompt is the sheet music, not a wrench.
- The piano still "decides" how to play each note based on everything it learned during years of practice (training). Your sheet music just steers which notes are most likely to come next.
- This is exactly the training-vs-inference split from [1.4 — Training vs. Inference](../01-ml-mindset/04-training-vs-inference.md): training produced `θ*` once, and it's now frozen. A prompt can't retrain the model, add knowledge it never saw, or change a single weight — it only changes `x`, the input, never `θ`.

## Why "instruct" is the wrong mental model

- Code instructs a computer: `if x > 5: print("big")` — deterministic, the same every time, and the computer has no say in the matter.
- A prompt doesn't work like that. It nudges a probability distribution over possible next tokens, and the model still samples from that distribution.
- Two people can write prompts that mean the same thing in English and get different results, because the model isn't parsing "meaning" the way a compiler parses syntax — it's asking "given everything I saw during training, what continuation is most likely to follow *this exact sequence of words*?"
- That's why prompt wording that seems trivial to a human (extra examples, a different order, a stray typo) can shift outputs a lot: you didn't change an instruction, you changed the evidence the model conditions on.

## From words to math

Recall probability notation from [4.1 — What Probability Measures](../04-probability-and-statistics/01-what-probability-measures.md): `P(A | B)` means "how likely is A, given B."

A language model, at inference time, is computing something of that shape for every next token:

```
P(next token | everything written so far)
```

Your prompt *is* "everything written so far." Change the prompt, and you change the thing on the right side of that `|` — which changes the whole distribution on the left. You never touch `θ*`, and you never touch the model's training data. You only ever touch the conditioning text.

```
prompt A: "Summarize this in one sentence:"     → P(next token | prompt A)
prompt B: "Summarize this for a 5-year-old:"    → P(next token | prompt B)
```

Same model, same frozen weights, two different conditional distributions — because the condition itself changed.

**Check yourself:** A colleague says "I instructed the model to always respond in JSON, but it didn't listen." Using the idea in this lesson, what's the more accurate way to describe what actually happened?

**Next:** [24.2 — Few-Shot Examples](02-few-shot-examples.md)
