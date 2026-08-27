# 26.1 — When Finetuning Beats Better Prompting

**One-sentence idea:** prompting and RAG hand the model new *information* at inference time, but finetuning is the only way to actually change *how the model behaves*, because that requires updating its weights.

**Builds on:** [25.4 — Putting the Full RAG Pipeline Together](../25-rag/04-putting-the-full-rag-pipeline-together.md)

## The picture

```
   PROMPTING / RAG                          FINETUNING
   (change the INPUT)                       (change the MODEL)

   weights θ*  ── frozen, never touch ──▶    weights θ*  ──▶  keep training  ──▶  new weights θ**
        │                                         │
        ▼                                         ▼
   "here are 3 retrieved docs,               model actually re-learns its
    now answer this question"                 own internal behavior —
        │                                      tone, format, a new skill
        ▼                                         │
   ŷ = f(x_with_extra_context; θ*)                ▼
                                            ŷ = f(x; θ**)   ← same input,
                                                              different model
   fast, cheap, reversible                  slow, one-time, changes the
   (just edit the prompt)                    model for every future call
```

## The everyday version

- Prompting is like handing a new employee a cheat sheet before every task: "here's the company style guide, here's today's ticket." Useful, but every time you want them to behave differently, you have to hand them a new cheat sheet.
- RAG is the same idea, automated: before answering, the system fetches the *right* cheat sheet for this specific question (see [25.1](../25-rag/01-why-llms-need-outside-knowledge.md)).
- Finetuning is different in kind: it's like sending the employee through actual training, so the new habit becomes second nature. You stop needing the cheat sheet because the behavior is now *in them*, not on a piece of paper you hand over each time.
- Both approaches can make a model answer better — but only one of them changes what the model *is*.

## Why prompting and RAG have a ceiling

- The model's weights (`θ*`) are frozen at inference time — recall from [1.4 — Training vs. Inference](../01-ml-mindset/04-training-vs-inference.md) that inference only ever *uses* `θ*`, it never touches it.
- Prompting and RAG work entirely on the input side: they change `x` (what you feed the model), never `θ*` (what the model knows how to do).
- That means they're limited to things that can be *explained in the prompt itself* — background facts, instructions, examples. Anything the model would need to be *shown thousands of times to internalize* (a tone, a house style, a skill it fundamentally lacks) can't be crammed into one prompt no matter how well written.
- The context window is also a hard ceiling — you can only fit so many retrieved documents or examples before you run out of room, and every one of them has to be re-processed on every single call.

## When each tool is the right one

- **Prompting** — the model already basically knows how to do this; you just need to phrase the request well or give it a couple of examples right in the prompt.
- **RAG** — the task depends on specific, possibly changing outside knowledge (documents, a database) that the model was never trained on and that's too large or too fresh to bake into weights.
- **Finetuning** — you need the model itself to change: a consistent tone or output format across every response, a narrow skill it currently does poorly, or behavior so specific to your task that no reasonable prompt reliably produces it.
- These aren't mutually exclusive — a finetuned model can still use RAG at inference time; finetuning changes *how* it behaves, RAG changes *what it knows right now*.

## From words to math

| Plain English | Symbol | What changes |
|---|---|---|
| prompting / RAG | `ŷ = f(x'; θ*)` | only `x` (the input gets richer) |
| finetuning | `ŷ = f(x; θ**)` | `θ*` itself, via more training |

The asterisk notation from [1.4](../01-ml-mindset/04-training-vs-inference.md) makes the distinction exact: prompting keeps `θ*` fixed and dresses up `x`; finetuning goes back through the training loop and produces a *new* frozen point, `θ**`.

**Check yourself:** A company wants their support chatbot to always respond in a specific brand voice, no matter what's asked. Prompting keeps drifting back to a generic tone after a few exchanges. Is this a job for better prompting, RAG, or finetuning — and why?

**Next:** [26.2 — What Actually Changes During Finetuning](02-what-actually-changes-during-finetuning.md)
