# 25.1 — Why LLMs Need Outside Knowledge

**One-sentence idea:** an LLM only knows what was baked into it during training, so it has no way to know your private documents or anything that happened after its training cutoff.

**Builds on:** [24.3 — System Prompts vs. User Prompts](../24-prompt-engineering/03-system-prompts-vs-user-prompts.md)

## The picture

```
   TRAINING DATA (frozen snapshot)                    THE REAL WORLD (keeps moving)
   ─────────────────────────────────                   ─────────────────────────────
   everything the model read,                           your company's internal wiki
   up to a cutoff date                                   this morning's news
        │                                                yesterday's price change
        ▼                                                a PDF only you have
   ┌───────────────┐                                          │
   │  pretraining  │  →  weights frozen (θ*)                  │
   └───────────────┘                                           │
        │                                                      │
        ▼                                                      ▼
   model "knows" everything            model has NEVER seen any of this —
   up to the cutoff, nothing after      it isn't in its weights at all
```

## The everyday version

- Imagine hiring a brilliant new employee who studied everything publicly available up to a fixed date, then walked into the office with **no orientation, no handbook, no email access**.
- Ask them a general-knowledge question from before that date — they'll nail it.
- Ask them "what's our refund policy?" or "what changed in the product last week?" — they will either say "I don't know" (best case) or **confidently guess** based on how similar-sounding policies usually work (worst case).
- That confident guess is exactly what an LLM does when it lacks the facts: it doesn't retrieve a blank — it pattern-matches to something plausible. This is [hallucination](../24-prompt-engineering/01-what-a-prompt-actually-controls.md): fluent, well-formed, and wrong.

## Two separate gaps, one root cause

- **The knowledge-cutoff gap** — the model's [pretraining](../20-pretraining-and-finetuning/01-what-pretraining-actually-trains-on.md) data has a last date. Anything after that date does not exist for the model, no matter how important it is.
- **The private-data gap** — even for things that exist *today*, the model was never shown your company's documents, your codebase, or your customer records. Public training data cannot contain what was never public.
- Both gaps have the same fix: instead of relying on what's frozen inside the model's weights, hand the model the missing facts **at the moment you ask the question**, inside the prompt itself.
- A [system prompt](../24-prompt-engineering/03-system-prompts-vs-user-prompts.md) can tell the model *how* to behave, but it cannot inject facts the model was never trained on — someone still has to find those facts and put them into the prompt. That "find the right facts and put them into the prompt, automatically, for every question" step is what the next lesson introduces.

## From words to math

| Plain English | Term | What it means |
|---|---|---|
| The date training data stopped being collected | **Knowledge cutoff** | Anything after this date is invisible to the model's weights |
| Facts learned during training, stored in the weights | **Parametric knowledge** | `θ*` from [training vs. inference](../01-ml-mindset/04-training-vs-inference.md) — fixed, can't be "looked up," only re-trained |
| A fluent but factually wrong answer | **Hallucination** | The model filling a knowledge gap with a plausible-sounding guess |
| Facts supplied at question-time instead of baked into weights | **Non-parametric / retrieved knowledge** | Lives outside the model, fetched fresh for each question — this is what Module 25 builds |

**Check yourself:** A company's LLM assistant was trained on data up to March 2025. In August 2026, a customer asks it about a product feature that shipped in June 2026. Why is the model likely to answer wrong even if it sounds confident — and what does it need in order to answer correctly?

**Next:** [25.2 — Retrieve, Then Generate](02-retrieve-then-generate.md)
