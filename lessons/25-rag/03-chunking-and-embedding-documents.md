# 25.3 — Chunking and Embedding Documents

**One-sentence idea:** before any question can be answered, every document has to be cut into small pieces called chunks, and each chunk has to be turned into an embedding vector so it can be found later.

**Builds on:** [25.2 — Retrieve, Then Generate](02-retrieve-then-generate.md)

## The picture

```
   one long document (e.g. a 50-page product manual)
   ┌──────────────────────────────────────────────┐
   │  intro... setup... troubleshooting... specs...│
   └──────────────────────────────────────────────┘
                        │  split into chunks
                        ▼
   ┌────────┐  ┌────────┐  ┌────────┐  ┌────────┐
   │ chunk 1│  │ chunk 2│  │ chunk 3│  │ chunk 4│   ← each a few hundred words
   └────────┘  └────────┘  └────────┘  └────────┘
       │            │           │           │   embed each one
       ▼            ▼           ▼           ▼
   [0.2,-0.5,..] [0.1,0.8,..] [-0.3,0.4,..] [0.6,-0.1,..]   ← vectors
       │            │           │           │
       └────────────┴─────┬─────┴───────────┘
                           ▼
                 stored in the vector database
                 (ready for 23.2's nearest-neighbor search)
```

## The everyday version

- Imagine turning a 50-page manual into a stack of **index cards**, one idea per card, so you can quickly pull out just the cards relevant to a question — instead of handing someone the entire manual every time.
- That's chunking: splitting a document into small, self-contained pieces before you ever get a question.
- Each index card then gets a "meaning fingerprint" — an [embedding](../21-embeddings/01-turning-words-into-vectors.md) — so a search can compare "which card is closest in meaning to this question" without re-reading every card's raw text each time.
- This all happens **before** any question is asked — it's a one-time setup step, unlike retrieval and generation, which happen on every query.

## Why chunk size is the whole game

- **Chunks too big** (e.g. a whole 50-page document as one "chunk"):
  - Its embedding is an average of *everything* in it — troubleshooting, specs, warranty terms, all blended together.
  - A specific question ("how do I reset the device?") won't stand out as closely matching that blended embedding, so relevant documents can get buried under irrelevant ones with a similarly diffuse embedding.
  - Even if it's retrieved, it may be too long to fit in the prompt alongside everything else the model needs — see [24.1](../24-prompt-engineering/01-what-a-prompt-actually-controls.md) on what a prompt can actually hold.
- **Chunks too small** (e.g. one sentence each):
  - A sentence like "Then press and hold for 10 seconds" is meaningless without the sentence before it ("First, unplug the device.").
  - Splitting mid-procedure loses the context that made the sentence useful in the first place — the retrieved chunk answers nothing on its own.
- **The sweet spot:** a chunk should be big enough to contain one complete, self-sufficient idea (a paragraph, a full procedure, one FAQ answer) and small enough that its embedding stays focused on that one idea rather than blurring several together.

## From words to math

| Plain English | Term | What it means |
|---|---|---|
| Cutting a document into smaller pieces | **Chunking** | Splitting text (usually by paragraph or sentence boundaries) into pieces of a target size |
| How much text each piece holds | **Chunk size** | Usually measured in words or tokens — too big blurs meaning, too small loses context |
| A vector capturing one chunk's meaning | **Embedding** | Same process as [21.1](../21-embeddings/01-turning-words-into-vectors.md), applied to each chunk independently |
| Where all the chunk vectors live, ready to be searched | **Vector database** | The storage + search structure from Module 23, indexed for [nearest-neighbor lookups](../23-vector-databases/02-nearest-neighbor-search.md) |

**Check yourself:** A 7-step "how to reset the device" procedure gets split so that steps 1–3 land in one chunk and steps 4–7 land in the next chunk. If a user asks "how do I reset the device?" and only the second chunk is retrieved, what will go wrong — and is that a chunk-size problem or a chunk-boundary problem?

**Next:** [25.4 — Putting the Full RAG Pipeline Together](04-putting-the-full-rag-pipeline-together.md)
