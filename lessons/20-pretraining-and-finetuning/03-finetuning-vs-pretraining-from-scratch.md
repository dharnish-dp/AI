# 20.3 — Finetuning vs. Pretraining From Scratch

**One-sentence idea:** finetuning is a short, extra round of training on a small labeled dataset that nudges an already-pretrained model toward one specific task, instead of training a whole new model from random weights.

**Builds on:** [20.2 — Transfer Learning](02-transfer-learning.md)

## The picture

```
   PRETRAINING FROM SCRATCH                  FINETUNING (starts from pretrained weights)
   ─────────────────────────                 ────────────────────────────────────────────

   random weights                            pretrained weights (already useful,
        │                                     see 20.2)
        ▼                                          │
   billions of unlabeled examples                  ▼
   (next-word prediction, 20.1)              thousands (or fewer) LABELED examples
        │                                    for ONE specific task
        ▼                                          │
   weeks/months of compute                         ▼
   massive cost                              hours/days of compute
        │                                    small cost
        ▼                                          │
   general-purpose weights                         ▼
                                              task-specialized weights
                                              (still remembers general
                                               knowledge underneath)
```

## The everyday version

- Back to the translator from [20.2](02-transfer-learning.md): Person B was already fluent and just needed "a short course on legal vocabulary."
- That short course is **finetuning** — a brief, focused round of extra learning on top of everything already known, aimed at one specific job.
- Building Person B's general fluency in the first place — the years of reading and conversation — was **pretraining from scratch**: the long, expensive, general-purpose phase that had to happen before any specialization was possible.
- You would never send someone through years of general language learning again just to teach them one new specialty — you finetune the fluency they already have. Likewise, you almost never retrain a language model from zero to teach it one new task.

## Why not always train from scratch?

- Training a large model from random weights on next-word prediction (pretraining, [20.1](01-what-pretraining-actually-trains-on.md)) requires a corpus of *billions* of examples and enormous compute, because the model has to learn grammar, facts, and patterns from nothing.
- A specific downstream task — say, classifying support tickets into 5 categories — usually only has a few hundred to a few thousand labeled examples available. That's nowhere near enough data to teach a randomly initialized model both "how language works in general" *and* "how to classify tickets" at the same time.
- Finetuning sidesteps this: the model already knows "how language works in general" (inherited from pretraining, per [20.2](02-transfer-learning.md)). The small labeled dataset only has to teach the *remaining* piece — how this specific task maps onto the knowledge already there.
- That's why finetuning can succeed with orders of magnitude less data and compute than pretraining from scratch would need to reach the same result.

## What finetuning changes, concretely

- The starting knobs are `θ_pretrained`, not random — exactly the transfer-learning setup from [20.2](02-transfer-learning.md).
- Training continues from there using ordinary labeled examples — pairs of `(input, correct answer)`, the same supervised setup from [1.3 — Types of Learning](../01-ml-mindset/03-types-of-learning.md) — rather than the self-generated next-word task from [20.1](01-what-pretraining-actually-trains-on.md).
- It typically runs for far fewer steps than pretraining, because the knobs only need small nudges toward the new task, not a full rebuild.
- The general knowledge from pretraining doesn't vanish — the goal is to *add* task-specific ability on top of it, not replace it.

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| starting knobs | `θ₀ = θ_pretrained` | already encodes general language knowledge |
| task-specific labeled data | `(x, y)` pairs | small — hundreds to thousands of examples |
| the loss being shrunk | `L(f(x; θ), y)` | same loss idea as [4.4 — What a Loss Function Measures](../04-probability-and-statistics/04-what-a-loss-function-measures.md) |
| training loop | gradient descent | same mechanism as [5.1 — What Training Actually Does](../05-how-machines-learn/01-what-training-actually-does.md), run for far fewer steps |
| result | `θ_finetuned` | close to `θ_pretrained`, with small adjustments toward the task |

```
pretraining from scratch:  random        --[billions of unlabeled examples]-->  θ_pretrained
finetuning:                θ_pretrained  --[small labeled dataset, few steps]--> θ_finetuned
```

The training *mechanism* — compare a guess to a target, compute a loss, adjust the knobs — is identical in both cases. What differs is the starting point of the knobs and the size of the dataset needed to get somewhere useful, and that difference is the entire reason finetuning is cheap while pretraining from scratch is not.

**Check yourself:** A company wants a model that can classify their internal support tickets. Why would finetuning a pretrained language model on 2,000 labeled tickets likely work better than training a brand-new model from random weights on those same 2,000 tickets?

**Next:** Module 20 complete. Continue to Module 21 — Embeddings (see [00-course-map.md](../00-course-map.md); not yet rewritten in this format).
