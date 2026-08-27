# 25.4 — Putting the Full RAG Pipeline Together

**One-sentence idea:** RAG is just chunking-and-embedding done once ahead of time, followed by retrieve-then-generate done fresh for every question — one continuous pipeline from raw documents to a grounded answer.

**Builds on:** [25.3 — Chunking and Embedding Documents](03-chunking-and-embedding-documents.md)

## The picture

```
   ═══════════════════ SETUP (done once, offline) ═══════════════════
   raw documents
        │
        ▼
   ┌──────────┐     split into chunks (25.3)
   │ CHUNKING │     "too big blurs meaning, too small loses context"
   └──────────┘
        │
        ▼
   ┌──────────┐     each chunk → a vector (21.1)
   │ EMBEDDING│
   └──────────┘
        │
        ▼
   ┌──────────────┐  every chunk vector stored, indexed for search
   │ VECTOR STORE │  (23.2 — nearest-neighbor search)
   └──────────────┘
        │
   ═══════════════════ QUERY TIME (done fresh, every question) ═════
        │
   "What's our refund policy for annual plans?"
        │
        ▼
   ┌──────────┐     embed the question — same embedding space as chunks
   │  EMBED   │
   └──────────┘
        │
        ▼
   ┌──────────────┐  find the closest-matching chunk vectors
   │ SEARCH STORE │  → e.g. the one chunk about annual-plan refunds
   └──────────────┘
        │
        ▼
   retrieved chunk(s)
   "Annual plans may be refunded within 30 days if unused..."
        │
        ▼
   ┌──────────────┐  question + retrieved chunk(s) → one prompt (24.1)
   │ BUILD PROMPT │
   └──────────────┘
        │
        ▼
   ┌──────────┐
   │   LLM    │
   └──────────┘
        │
        ▼
   "Yes — annual plans can be refunded within 30 days if unused."
   (an answer the model could NOT have given from memory alone, 25.1)
```

## Tracing one question through every piece

- **Offline, before anyone asks anything** — a company's refund-policy PDF is split into chunks by [25.3](03-chunking-and-embedding-documents.md): one chunk per policy paragraph, each a self-contained idea. Each chunk is embedded into a vector and stored in a vector database, exactly as in [23.1–23.2](../23-vector-databases/02-nearest-neighbor-search.md).
- **A customer asks:** "What's our refund policy for annual plans?" This question exists only because the model's own training data — frozen at some cutoff — never contained this company's internal policy. That's the gap identified in [25.1](01-why-llms-need-outside-knowledge.md).
- **Retrieval:** the question is embedded into the same vector space the chunks live in, and a nearest-neighbor search finds the chunk(s) whose vectors are closest — ideally the exact paragraph about annual-plan refunds, not the one about monthly plans.
- **Generation:** the retrieved chunk is inserted directly into the prompt alongside the question, following the mechanics of [25.2](02-retrieve-then-generate.md) and [24.1](../24-prompt-engineering/01-what-a-prompt-actually-controls.md). The LLM never touches its own frozen memory for the *facts* — it reads them straight off the page it was just handed.
- **The answer** is grounded: it can be traced back to a specific chunk of a specific document, which is exactly what pure-memory generation could never offer.

## Why the order of these lessons is the order of failure points

- Get [25.3](03-chunking-and-embedding-documents.md) wrong (bad chunking) → the right facts might not even be *searchable* as one coherent unit.
- Get [25.2](02-retrieve-then-generate.md)'s retrieval step wrong → the right chunk exists but never gets found for this question.
- Get the generation step wrong (e.g. no instruction to stick to the retrieved text) → the model ignores the retrieved chunk and falls back to guessing, undoing everything retrieval did.
- Each stage can only pass along what the previous stage handed it — a RAG pipeline is exactly as good as its weakest single stage.

## From words to math

| Stage | Plain English | Runs when |
|---|---|---|
| Chunking | split documents into self-contained pieces | once, offline, per document |
| Embedding | turn each chunk (and later, each query) into a vector | once per chunk offline; once per query online |
| Retrieval | `top_k = nearest_neighbors(embed(query), vector_store)` | fresh, every query |
| Prompt building | `prompt = query + top_k chunks` | fresh, every query |
| Generation | `answer = LLM(prompt)` | fresh, every query |

**Check yourself:** Suppose the chunking and embedding steps are done perfectly, but the generation prompt never tells the model to prefer the retrieved text over its own memory. Walk through which of the five stages above would still succeed, and which single stage failing here would be enough to make the final answer wrong.

**Next:** Module 25 complete. Continue to Module 26 — Finetuning LLMs (see [00-course-map.md](../00-course-map.md); not yet rewritten in this format).
