# 25.2 — Retrieve, Then Generate

**One-sentence idea:** RAG answers a question in two stages — first search for the most relevant text, then hand that text to the LLM inside the prompt so it generates its answer from evidence instead of from memory.

**Builds on:** [25.1 — Why LLMs Need Outside Knowledge](01-why-llms-need-outside-knowledge.md)

## The picture

```
   user's question
   "What's our refund policy for annual plans?"
          │
          ▼
   ┌──────────────┐
   │    EMBED     │   turn the question into a vector
   └──────────────┘   (see 21.1 — Turning Words into Vectors)
          │
          ▼
   ┌──────────────────────────┐
   │   SEARCH VECTOR DATABASE │   find the stored chunks whose vectors
   │   (nearest-neighbor)     │   are closest to the question's vector
   └──────────────────────────┘   (see 23.2 — Nearest-Neighbor Search)
          │
          ▼
   retrieved chunks
   ┌───────────────────────────────┐
   │ "Annual plans may be refunded │
   │  within 30 days if unused..." │
   └───────────────────────────────┘
          │
          ▼
   ┌──────────────────────────┐
   │  INSERT INTO THE PROMPT  │   question + retrieved text, together
   └──────────────────────────┘   (see 24.1 — What a Prompt Actually Controls)
          │
          ▼
   ┌──────────────────────────┐
   │          LLM             │
   └──────────────────────────┘
          │
          ▼
   answer, grounded in the retrieved text
   "Annual plans can be refunded within 30 days if unused."
```

## The everyday version

- Think of the difference between a **closed-book exam** and an **open-book exam**.
- A model answering from pure memory (no retrieval) is taking a closed-book exam — it can only use what it memorized during training.
- RAG turns every question into an open-book exam: before answering, go find the one or two most relevant pages, put them on the desk in front of the model, and *then* ask the question.
- The model is still the one writing the answer — it still has to read the retrieved pages and phrase a response — but it no longer has to guess at facts it never had.

## Two jobs, done in order

- **Retrieve** — find text that's actually relevant to *this* question, out of a large pool of documents. This is a search problem, solved with the same "find the closest vectors" mechanism from [23.2 — Nearest-Neighbor Search](../23-vector-databases/02-nearest-neighbor-search.md): embed the query, embed every candidate chunk ahead of time, and return the chunks whose embeddings are closest.
- **Generate** — take those retrieved chunks and place them directly inside the prompt, alongside the original question, then let the LLM produce the answer. The retrieved text becomes part of the [prompt's content](../24-prompt-engineering/01-what-a-prompt-actually-controls.md), not part of the model's weights.
- Retrieval never changes the model itself — no retraining happens. Every new question just triggers a fresh search and a fresh prompt.

## From words to math

| Plain English | Term | What it means |
|---|---|---|
| Turn the question into a vector | `embed(query)` | Same embedding process as any text, from [21.1](../21-embeddings/01-turning-words-into-vectors.md) |
| Find the closest stored chunks | `retrieve(embed(query), k)` | Nearest-neighbor search over the vector database, returns the top `k` chunks |
| Question + retrieved chunks, combined into one prompt | `prompt = build(query, retrieved_chunks)` | Ordinary prompt construction — the retrieved text is just more prompt content |
| The model's output, conditioned on that prompt | `answer = LLM(prompt)` | Standard [inference](../01-ml-mindset/04-training-vs-inference.md) — nothing about the model changes |

**Check yourself:** If the retrieval step returns the *wrong* chunks (say, an unrelated policy document), can the generation step still produce a correct answer? What does that tell you about which half of the pipeline matters more?

**Next:** [25.3 — Chunking and Embedding Documents](03-chunking-and-embedding-documents.md)
