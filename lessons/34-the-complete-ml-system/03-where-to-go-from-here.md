# 34.3 — Where to Go From Here

**One-sentence idea:** you now have enough vocabulary and mechanism to actually build something and to actually read the papers — so do both, starting today.

**Builds on:** [34.2 — An End-to-End System, Traced Through](02-an-end-to-end-system-traced-through.md)

## The picture

```
   READING THIS COURSE            BUILDING SOMETHING REAL
  ─────────────────────          ─────────────────────────
   knowledge sits flat            knowledge gets tested against
   and un-tested                  reality, and reshapes itself
   ┌─────────────┐                around every place it broke
   │  concepts   │                        ┌─────────────┐
   │  concepts   │      ──▶               │   concepts  │
   │  concepts   │                        │  ╲   │   ╱  │  ← load-bearing now,
   └─────────────┘                        │   ╲  │  ╱   │    because something
                                           └────╲─┴─╱────┘    real depends on them
                                                 (your project)
```

Everything else in this lesson is just detail on top of that one picture.

## Do this first: build one thing, end to end

- Pick a problem small enough to finish in a couple of weeks, but real enough that it has messy data and an actual user (even if the user is just you).
- Take it through every layer from [34.2](02-an-end-to-end-system-traced-through.md): get real data, build features or embeddings, train or finetune something, serve it, and — this is the part almost everyone skips — watch it for a week and see how it degrades.
- Good starter shapes, ranked by how fast they teach you something:
  - A **classic-ML project** (tabular data + [gradient boosting](../08-gradient-boosting/01-learning-from-the-last-models-mistakes.md) + a small [FastAPI](../31-model-serving/03-serving-infrastructure-basics.md) endpoint) if you want the fastest possible full loop.
  - A **RAG project** over documents you actually care about (your own notes, a hobby's rulebook, a codebase) — cheap, fast to see working, and forces you to feel [chunking](../25-rag/03-chunking-and-embedding-documents.md) and [retrieval quality](../23-vector-databases/02-nearest-neighbor-search.md) firsthand.
  - A **small finetune** ([26.3](../26-finetuning-llms/03-lora.md), LoRA) of an open model on a narrow style or task — the fastest way to feel what finetuning actually changes versus what prompting alone can't do.
- The single biggest lesson waiting for you here isn't in this course: **your first real dataset will be worse than every dataset you practiced on.** That gap is where the actual skill lives.

## Then pick one specialization to go deep on

You don't need to be equally deep in all 34 modules — nobody is. Pick based on what pulled at your attention while reading:

- **Liked Modules 6-11 most?** Go deep on tabular ML and causal inference — this is most of applied data science and a huge share of industry ML roles.
- **Liked Modules 12-18 most?** Go deep on a specific architecture family (vision, audio, or sequence models) and actually implement one from raw tensors, no framework shortcuts.
- **Liked Modules 19-27 most?** Go deep on LLM applications — RAG systems, agents, evals for generative output — this is the fastest-moving and most hireable specialization right now.
- **Liked Modules 28-33 most?** Go deep on ML infrastructure — serving, monitoring, distributed training. This is the specialization with the least competition relative to demand, because it requires both software engineering and ML fluency.

## Now read papers — you can actually follow them

These stop being intimidating once you have the vocabulary from this course. Read them in this order:

- **"Attention Is All You Need"** (Vaswani et al., 2017) — you already know self-attention ([18.2](../18-attention-mechanism/02-query-key-value.md)) and the transformer block ([19.2](../19-transformers/02-inside-one-transformer-block.md)); this paper is now a confirmation of what you know, not a wall of unfamiliar notation.
- **"Deep Residual Learning for Image Recognition"** (He et al., 2015) — the ResNet paper; a clean example of a simple architectural idea (skip connections) solving a training problem you already understand from [17.3](../17-rnns-and-lstms/03-the-vanishing-gradient-problem.md) and [14.3](../14-optimization/03-momentum.md).
- **"LoRA: Low-Rank Adaptation of Large Language Models"** (Hu et al., 2021) — directly extends [26.3](../26-finetuning-llms/03-lora.md); short, and satisfying to read right after finetuning something yourself.
- After those three, follow whatever your chosen specialization above points you toward next — you'll now recognize enough of a new paper's building blocks to know which ten minutes of background reading will unlock the rest of it.

## From words to math

There's no new formula here — this lesson is the one place in the whole course where the math is finished and the only variable left is *you actually running it*.

```
 knowledge_that_sticks  =  concept  ×  (did you build something that depended on it)
```

That's not a real equation. It's the entire point of this course anyway.

**Check yourself:** Name the one project you're going to build first, and the single layer from [34.2](02-an-end-to-end-system-traced-through.md) you expect to be hardest for you personally — that's the layer worth starting with, not saving for last.

**Next:** There is no next lesson — you've completed the course. Go build something real; that's the only way any of this becomes permanent.
