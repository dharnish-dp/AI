# 23.1 — Why Searching by Meaning Needs Vectors

**One-sentence idea:** finding things by what they *mean* instead of by the exact words they contain requires turning text into vectors first, because only vectors have a notion of "close" and "far."

**Builds on:** [22.3 — Prompts vs. Completions](../22-llm-apis/03-prompts-vs-completions.md)

## The picture

```
   KEYWORD SEARCH                          SEARCH BY MEANING
   ────────────────                        ──────────────────

   query: "puppy training"                 query: "puppy training"
                                                    │
   scans text for the                                ▼ embed
   literal words                            [0.2, -0.7, 0.9, ...]
   "puppy" and "training"                            │
                                                    compare distance to
   document: "how to raise                  every stored vector
   a young dog" ──▶ NO MATCH                        │
   (shares zero words!)                              ▼
                                            [0.3, -0.6, 0.8, ...]
                                            "how to raise a young dog"
                                                 ──▶ MATCH (nearby!)
```

## The everyday version

- Keyword search is like a librarian who only checks whether your search words appear on the page — literally, character for character.
- Ask that librarian for "puppy training" and they'll walk right past a perfect book titled "Raising a Young Dog," because it doesn't contain either of your words.
- Searching "by meaning" means asking a different question: not *"does this text contain my words?"* but *"is this text about the same thing as my words?"*
- A computer can't compare "meaning" directly — meaning isn't a string it can pattern-match. What it *can* compare are lists of numbers.
- That's exactly what an embedding is: a list of numbers standing in for a piece of text, where texts with similar meaning get placed near each other, from [21.2 — Similar Meaning = Nearby Vectors](../21-embeddings/02-similar-meaning-equals-nearby-vectors.md).
- So "search by meaning" becomes a two-step recipe: (1) turn everything — the documents and the query — into vectors, (2) find which stored vectors sit closest to the query's vector.

## Why "closest" has to mean something mathematical

- "Close" can't just be a vibe — a computer needs a number it can compute and compare.
- The tool for that is the same one that turns two vectors into a single number of "how aligned are these": the dot product, from [2.3 — The Dot Product](../02-vectors-and-matrices/03-the-dot-product.md).
- In practice, search systems normalize that into **cosine similarity** — the dot product adjusted so it only measures *direction* (are these two vectors pointing the same way?), not raw size. Two embeddings pointing in nearly the same direction get a similarity near 1; unrelated ones get a similarity near 0.
- This is the entire mechanism behind "semantic search," "AI-powered search," and the retrieval step you'll see again in Module 25's RAG pipeline: embed everything once, then rank by similarity at query time.

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| Turn the query into a vector | `q = embed(query)` | same embedding model used on the documents |
| Turn each stored document into a vector | `dᵢ = embed(docᵢ)` | done once, ahead of time |
| How aligned are two vectors? | `q · dᵢ` | the dot product — bigger means more aligned |
| Direction-only version | `cos_sim(q, dᵢ) = (q · dᵢ) / (‖q‖ ‖dᵢ‖)` | ignores vector length, keeps only "same direction-ness" |
| The search result | `argmax_i cos_sim(q, dᵢ)` | the document whose vector points closest to the query's |

**Check yourself:** Why would a keyword search for "automobile" fail to find a document that only ever uses the word "car," and why does embedding both words tend to fix that?

**Next:** [23.2 — Nearest-Neighbor Search, Intuitively](02-nearest-neighbor-search.md)
