# Lesson 25 — RAG: Retrieval Augmented Generation

## Goal
Build production-ready RAG systems. RAG solves the two biggest LLM limitations:
outdated knowledge and hallucination. It's the most widely deployed LLM architecture
in production today.

## Prerequisites
Lesson 21 — Embeddings, Lesson 22 — LLM APIs, Lesson 23 — Vector Databases, Lesson 24 — Prompt Engineering

## After This Lesson You Will Be Able To
- Build a complete RAG pipeline from scratch
- Implement chunking, embedding, and retrieval correctly
- Use vector databases (Chroma, Pinecone) for production scale
- Improve retrieval quality with advanced techniques

---

## Why RAG?

### Problem 1: Knowledge Cutoff

LLMs are trained on static data. They don't know:
- Events after their training cutoff
- Your company's internal documents
- Your specific product documentation
- Real-time data (prices, news, inventory)

### Problem 2: Hallucination

LLMs generate plausible-sounding but false information when they don't know the answer.
Without grounding in actual facts, they make things up.

### RAG Solution

```
USER QUESTION
     ↓
RETRIEVE: find the most relevant chunks from your document store
     ↓
AUGMENT: add retrieved chunks to the prompt as context
     ↓
GENERATE: LLM answers using the provided context (not just memory)
     ↓
ANSWER (grounded in your documents)
```

The LLM can now say "According to the documentation..." with actual documentation in context.
If information isn't in the retrieved documents, a well-prompted model says "I don't know."

---

## The Complete RAG Pipeline

```
INDEXING (done once):
  1. Load documents
  2. Split into chunks
  3. Generate embeddings for each chunk
  4. Store in vector database

QUERYING (done at runtime):
  1. Embed the user's question
  2. Find K most similar chunks (ANN search)
  3. Build prompt with question + chunks as context
  4. Generate answer
```

---

## Step 1: Document Loading and Chunking

```python
from pathlib import Path
import re

def load_documents(directory):
    """Load all text files from a directory."""
    docs = []
    for path in Path(directory).glob("**/*.txt"):
        text = path.read_text(encoding='utf-8')
        docs.append({"text": text, "source": str(path)})
    return docs

def chunk_text(text, chunk_size=500, overlap=100):
    """
    Split text into overlapping chunks.
    Overlap ensures context from one chunk is available in adjacent chunks.
    """
    # Split into sentences first (better than arbitrary character splits)
    sentences = re.split(r'(?<=[.!?]) +', text)

    chunks = []
    current_chunk = []
    current_length = 0

    for sentence in sentences:
        sentence_len = len(sentence.split())
        if current_length + sentence_len > chunk_size and current_chunk:
            chunk_text = ' '.join(current_chunk)
            chunks.append(chunk_text)
            # Keep last N words for overlap
            overlap_words = ' '.join(current_chunk).split()[-overlap:]
            current_chunk = [' '.join(overlap_words)]
            current_length = len(overlap_words)
        current_chunk.append(sentence)
        current_length += sentence_len

    if current_chunk:
        chunks.append(' '.join(current_chunk))

    return chunks

# Process all documents
all_chunks = []
docs = load_documents("./documents")
for doc in docs:
    chunks = chunk_text(doc["text"])
    for i, chunk in enumerate(chunks):
        all_chunks.append({
            "text": chunk,
            "source": doc["source"],
            "chunk_id": f"{doc['source']}_{i}"
        })

print(f"Total chunks: {len(all_chunks)}")
```

### Worked Example: How Many Chunks Will You Get?

Before running the indexing job against a real corpus, you should be able to predict
roughly how many chunks (and therefore how many embedding calls or GPU forward passes)
it will produce.

With `chunk_size=500` words and `overlap=100` words, each new chunk after the first
advances the sliding window by a **stride** of:

```
stride = chunk_size - overlap = 500 - 100 = 400 words/chunk
```

For a document of `L` words, after the first chunk (500 words) is emitted, the
remaining `L - 500` words are covered at 400 words per subsequent chunk, so:

```
num_chunks ≈ 1 + ceil((L - chunk_size) / stride)     (for L > chunk_size)
```

**Numeric example.** A product manual has `L = 12,450` words:

```
num_chunks ≈ 1 + ceil((12450 - 500) / 400)
           = 1 + ceil(11950 / 400)
           = 1 + ceil(29.875)
           = 1 + 30
           = 31 chunks
```

At `all-MiniLM-L6-v2` speeds (~1,000 chunks/sec on a single GPU, ~50-100 chunks/sec on
CPU), embedding 31 chunks is instant — but apply the same formula to a corpus of 40
such manuals (10,000,000 words total, ~250,000 words/manual on average) and you get
roughly `1 + ceil((250000-500)/400) ≈ 624` chunks per manual, or **~25,000 chunks
across the corpus**. That number is exactly what tells you whether a local ChromaDB
instance (comfortable up to a few million vectors) is enough, or whether you need a
managed, sharded vector store from day one.

---

## Step 2: Indexing with ChromaDB (Local Vector Database)

```python
import chromadb
from sentence_transformers import SentenceTransformer

# Initialize embedding model and vector database
embed_model = SentenceTransformer('all-MiniLM-L6-v2')  # fast, good quality, free
client      = chromadb.PersistentClient(path="./chroma_db")  # persists to disk
collection  = client.get_or_create_collection(
    name="documents",
    metadata={"hnsw:space": "cosine"}   # use cosine similarity
)

def index_documents(chunks, batch_size=100):
    """Embed and store all chunks in ChromaDB."""
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i+batch_size]

        texts      = [c["text"]     for c in batch]
        ids        = [c["chunk_id"] for c in batch]
        metadatas  = [{"source": c["source"], "text": c["text"]} for c in batch]

        embeddings = embed_model.encode(texts).tolist()

        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )
        print(f"Indexed {min(i+batch_size, len(chunks))}/{len(chunks)} chunks")

# Build the index once
index_documents(all_chunks)
print(f"Total indexed: {collection.count()} chunks")
```

---

## Step 3: Retrieval

```python
def retrieve(query, top_k=5):
    """Find the most relevant chunks for a query."""
    query_embedding = embed_model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=['documents', 'metadatas', 'distances']
    )

    retrieved = []
    for doc, meta, distance in zip(
        results['documents'][0],
        results['metadatas'][0],
        results['distances'][0]
    ):
        similarity = 1 - distance   # chroma returns cosine distance, convert to similarity
        retrieved.append({
            "text":   doc,
            "source": meta["source"],
            "score":  similarity
        })

    return retrieved

# Test retrieval
results = retrieve("How do I configure the database connection?")
for r in results:
    print(f"[{r['score']:.3f}] {r['source']}: {r['text'][:100]}...")
```

---

## Deriving Cosine Similarity From First Principles

The `retrieve()` function above trusts ChromaDB to compute `1 - distance` and call it
similarity. To debug retrieval quality you need to know exactly what that number means
and where it comes from.

### Derivation

Start from the **law of cosines** for two vectors **a** and **b** separated by angle θ,
treating `a - b` as the third side of a triangle:

```
|a - b|² = |a|² + |b|² - 2|a||b|cos(θ)                      (law of cosines)
```

Now expand the left-hand side using the definition of squared vector norm,
`|v|² = v·v`:

```
|a - b|² = (a - b)·(a - b)
         = a·a - a·b - b·a + b·b
         = |a|² - 2(a·b) + |b|²                              (since a·b = b·a)
```

Both expressions equal `|a - b|²`, so set them equal to each other:

```
|a|² - 2(a·b) + |b|² = |a|² + |b|² - 2|a||b|cos(θ)
```

Subtract `|a|² + |b|²` from both sides:

```
-2(a·b) = -2|a||b|cos(θ)
```

Divide both sides by `-2`:

```
a·b = |a||b|cos(θ)
```

Solve for `cos(θ)` — this **is** cosine similarity:

```
cos(θ) = (a·b) / (|a||b|)  =  Σᵢ aᵢbᵢ  /  (√Σᵢaᵢ² · √Σᵢbᵢ²)
```

This is exactly why cosine similarity is described as "the dot product of the
normalized vectors": if you first normalize both vectors to unit length
(â = a/|a|, b̂ = b/|b|), then `â·b̂ = (a·b)/(|a||b|) = cos(θ)`. **Magnitude cancels out
completely** — a vector scaled by any positive constant `k` has identical cosine
similarity to every other vector, because
`(ka)·b / (|ka||b|) = k(a·b) / (k|a||b|) = (a·b)/(|a||b|)`. This is why embedding models
are trained so that *direction* encodes meaning, not magnitude — and why cosine
similarity, not Euclidean distance, is the standard metric for text embeddings.

### Worked Example 1 — Two 4-Dimensional Vectors

Suppose a query and a candidate chunk produce these (toy, 4-dimensional) embeddings:

```
a = [1, 2, 3, 0]     (candidate chunk)
b = [2, 1, 0, 1]     (query)
```

**Step 1 — dot product:**

```
a·b = (1)(2) + (2)(1) + (3)(0) + (0)(1) = 2 + 2 + 0 + 0 = 4
```

**Step 2 — norm of a:**

```
|a| = √(1² + 2² + 3² + 0²) = √(1 + 4 + 9 + 0) = √14 = 3.7417
```

**Step 3 — norm of b:**

```
|b| = √(2² + 1² + 0² + 1²) = √(4 + 1 + 0 + 1) = √6 = 2.4495
```

**Step 4 — cosine similarity:**

```
cos(θ) = 4 / (3.7417 × 2.4495) = 4 / 9.1652 = 0.4365
```

A similarity of 0.4365 is mediocre — this candidate would likely rank below several
other chunks in a top-5 retrieval and might not make the cut.

### Worked Example 2 — Near-Duplicate Chunks (the Harder, Production-Relevant Case)

The failure mode that actually bites teams in production isn't low similarity — it's
**two different chunks scoring almost identically high** because of chunk overlap.
Take two adjacent, heavily-overlapping chunks (6-dimensional, with negative components
this time, which is realistic — embedding coordinates are almost always signed):

```
a = [0.20, -0.50, 0.80, 0.10, -0.30, 0.60]   (chunk N)
b = [0.25, -0.45, 0.75, 0.05, -0.35, 0.65]   (chunk N+1, 80% overlapping text)
```

**Step 1 — dot product:**

```
a·b = (0.20)(0.25) + (-0.50)(-0.45) + (0.80)(0.75) + (0.10)(0.05) + (-0.30)(-0.35) + (0.60)(0.65)
    = 0.0500 + 0.2250 + 0.6000 + 0.0050 + 0.1050 + 0.3900
    = 1.3750
```

**Step 2 — norm of a:**

```
|a| = √(0.04 + 0.25 + 0.64 + 0.01 + 0.09 + 0.36) = √1.39 = 1.1790
```

**Step 3 — norm of b:**

```
|b| = √(0.0625 + 0.2025 + 0.5625 + 0.0025 + 0.1225 + 0.4225) = √1.3750 = 1.1726
```

**Step 4 — cosine similarity:**

```
cos(θ) = 1.3750 / (1.1790 × 1.1726) = 1.3750 / 1.3826 = 0.9945
```

`0.9945` is the signature of near-duplicate chunks — this is what happens with
`overlap=400` on a `chunk_size=500` window (80% overlap). Both chunks will show up in
a top-5 retrieval with scores within 0.001 of each other, silently consuming 2 of your
5 context slots with redundant text. See "Failure Modes" below for the fix (Maximal
Marginal Relevance / diversity-aware reranking).

---

## Step 4: Generation with Grounding

```python
from anthropic import Anthropic

client = Anthropic()

def rag_query(question, top_k=5):
    """Full RAG pipeline: retrieve + generate."""

    # Retrieve relevant chunks
    chunks = retrieve(question, top_k=top_k)

    # Format retrieved context
    context = "\n\n---\n\n".join([
        f"Source: {c['source']}\n{c['text']}"
        for c in chunks
    ])

    # Build grounded prompt
    prompt = f"""Answer the following question using ONLY the information provided
in the context below. If the answer cannot be found in the context, say
"I don't have information about this in the provided documents."

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}]
    )

    return {
        "answer": response.content[0].text,
        "sources": [c["source"] for c in chunks],
        "chunks_used": len(chunks)
    }

# Use it
result = rag_query("What are the system requirements?")
print(result["answer"])
print("\nSources:", result["sources"])
```

---

## Advanced RAG Improvements

### Hybrid Search — BM25 + Semantic

```python
from rank_bm25 import BM25Okapi

# BM25: keyword search (catches exact matches semantic search misses)
def build_bm25_index(chunks):
    tokenized = [c["text"].lower().split() for c in chunks]
    return BM25Okapi(tokenized)

def hybrid_retrieve(query, chunks, bm25_index, embed_model, collection,
                    top_k=5, alpha=0.5):
    """
    Combine BM25 (keyword) and semantic search.
    alpha=0.5: equal weight. alpha=1.0: pure semantic. alpha=0.0: pure BM25.
    """
    # Semantic scores
    sem_results = retrieve(query, top_k=top_k*2)
    sem_scores = {r["text"]: r["score"] for r in sem_results}

    # BM25 scores
    tokenized_query = query.lower().split()
    bm25_raw = bm25_index.get_scores(tokenized_query)
    bm25_scores = {chunks[i]["text"]: score for i, score in enumerate(bm25_raw)}

    # Normalize and combine
    all_texts = set(sem_scores.keys()) | set(bm25_scores.keys())
    combined = {}
    for text in all_texts:
        sem = sem_scores.get(text, 0)
        bm = bm25_scores.get(text, 0)
        combined[text] = alpha * sem + (1-alpha) * bm

    # Sort and return top-k
    return sorted(combined.items(), key=lambda x: -x[1])[:top_k]
```

### Deriving BM25 From First Principles

The code above calls `BM25Okapi(...).get_scores(...)` as a black box. Here is exactly
what number it computes and why, since BM25 scores need to be normalized before being
combined with cosine similarities (as `hybrid_retrieve` does with `alpha`).

**The full BM25 formula** for a document `D` and query `Q = {q₁, ..., qₙ}`:

```
score(D, Q) = Σᵢ IDF(qᵢ) · f(qᵢ, D)·(k₁ + 1)
                  ─────────────────────────────────────
                  f(qᵢ, D) + k₁·(1 - b + b·|D|/avgdl)
```

where `f(qᵢ, D)` is the raw term frequency of term `qᵢ` in document `D`, `|D|` is the
document length in words, `avgdl` is the average document length across the corpus,
and `k₁` (typically 1.2-2.0) and `b` (typically 0.75) are tuning constants.

**Deriving the IDF term.** BM25's IDF comes from the Robertson-Spärck Jones
probabilistic relevance model. Let `N` be the total number of documents in the corpus
and `n(qᵢ)` be the number of documents containing term `qᵢ`. Modeling the log-odds that
a random document is relevant given it contains `qᵢ` versus given it does not, with a
0.5 continuity correction to avoid division by zero when `n(qᵢ)=0` or `n(qᵢ)=N`, gives:

```
IDF(qᵢ) = ln( (N - n(qᵢ) + 0.5) / (n(qᵢ) + 0.5)  +  1 )
```

Read the fraction directly: if a term appears in almost every document
(`n(qᵢ) ≈ N`), the numerator `N - n(qᵢ) + 0.5` shrinks toward `0.5` while the
denominator `n(qᵢ) + 0.5` grows toward `N + 0.5`, so the ratio → 0 and
`IDF → ln(1) = 0` — a ubiquitous term (like "the") contributes nothing. If a term is
rare (`n(qᵢ) ≈ 1`), the ratio is large and `IDF` is large — a rare, distinctive term
(like "kubernetes" or an error code) contributes heavily. The `+1` inside the log
guarantees `IDF ≥ 0` even for terms in more than half the corpus.

**Deriving the length-normalized term-frequency saturation.** Raw term frequency
`f(qᵢ, D)` can't be used directly for two reasons: (1) a term appearing 10 times isn't
10x as relevant as appearing once — relevance saturates, and (2) a 2,000-word document
naturally contains more term occurrences than a 200-word document with no gain in
actual relevance. BM25 handles both with the fraction
`f·(k₁+1) / (f + k₁·(1-b+b·|D|/avgdl))`. As `f → ∞`, this fraction → `k₁+1` (a hard
ceiling — this is the saturation). The denominator's `|D|/avgdl` term penalizes long
documents: if `|D| > avgdl`, the length-normalization factor `1-b+b·|D|/avgdl` exceeds
1, inflating the denominator and *reducing* the score for the same raw term frequency —
exactly compensating for the fact that long documents rack up term hits by sheer volume.

### Worked Example — Computing BM25 by Hand

Corpus of `N = 10` documents. Query = `"database timeout error"`. Average document
length `avgdl = 100` words. Constants: `k₁ = 1.5`, `b = 0.75`.

Document frequencies across the corpus: `"database"` appears in `n = 4` documents,
`"timeout"` in `n = 2` documents, `"error"` in `n = 5` documents.

Candidate document `D` has `|D| = 120` words, with raw term frequencies
`f(database, D) = 3`, `f(timeout, D) = 1`, `f(error, D) = 2`.

**Step 1 — IDF for each query term:**

```
IDF(database) = ln((10 - 4 + 0.5)/(4 + 0.5) + 1) = ln(6.5/4.5 + 1) = ln(2.4444) = 0.8938
IDF(timeout)  = ln((10 - 2 + 0.5)/(2 + 0.5) + 1) = ln(8.5/2.5 + 1) = ln(4.4000) = 1.4816
IDF(error)    = ln((10 - 5 + 0.5)/(5 + 0.5) + 1) = ln(5.5/5.5 + 1) = ln(2.0000) = 0.6931
```

Notice `"error"` has the lowest IDF (0.6931) because it's the least distinctive term —
it appears in half the corpus.

**Step 2 — length normalization factor** (shared across all terms for this document):

```
1 - b + b·|D|/avgdl = 1 - 0.75 + 0.75·(120/100) = 0.25 + 0.75·1.2 = 0.25 + 0.9 = 1.15
```

**Step 3 — saturated term frequency for each term** (using `k₁·1.15 = 1.5 × 1.15 = 1.725`):

```
database:  3·(1.5+1) / (3 + 1.725) = 3·2.5/4.725 = 7.5/4.725 = 1.5873
timeout:   1·(1.5+1) / (1 + 1.725) = 1·2.5/2.725 = 2.5/2.725 = 0.9174
error:     2·(1.5+1) / (2 + 1.725) = 2·2.5/3.725 = 5.0/3.725 = 1.3423
```

**Step 4 — multiply each by its IDF and sum:**

```
database: 0.8938 × 1.5873 = 1.4188
timeout:  1.4816 × 0.9174 = 1.3596
error:    0.6931 × 1.3423 = 0.9304

BM25(D, Q) = 1.4188 + 1.3596 + 0.9304 = 3.7088
```

A second document `D'` that also contains all three terms but is 4x longer
(`|D'| = 480` words, same raw frequencies) has length-norm factor
`0.25 + 0.75×(480/100) = 0.25 + 3.6 = 3.85`, pushing the denominators up sharply — e.g.
for `"database"`: `3 + 1.5×3.85 = 8.775`, giving `3×2.5/8.775 = 0.8547` versus `1.5873`
(nearly half the score for the same raw hits). This is BM25 correctly penalizing the
longer document for not being more relevant, merely longer.

### Re-ranking

```python
from sentence_transformers import CrossEncoder

# Cross-encoder re-ranker: slower but more accurate than bi-encoder
reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

def rerank_results(query, retrieved_chunks, top_k=3):
    """Re-rank retrieved chunks using a cross-encoder."""
    pairs = [(query, chunk["text"]) for chunk in retrieved_chunks]
    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(retrieved_chunks, scores),
        key=lambda x: -x[1]
    )
    return [chunk for chunk, score in ranked[:top_k]]

# Pipeline: retrieve 10 → rerank → keep top 3 for generation
# This is the "retrieve-then-rerank" pattern used in production
```

### Query Expansion

```python
def expand_query(query, client):
    """Generate alternative phrasings to improve recall."""
    response = client.messages.create(
        model="claude-haiku-4-5-20251001",   # fast, cheap for this task
        max_tokens=200,
        messages=[{"role": "user", "content":
            f"Generate 3 alternative phrasings of this question for document retrieval.\n"
            f"Return as JSON array.\n\nQuestion: {query}"}]
    )
    alternatives = json.loads(response.content[0].text)
    return [query] + alternatives   # original + 3 alternatives

def multi_query_retrieve(query, top_k=5):
    """Retrieve using multiple query phrasings, deduplicate."""
    queries = expand_query(query, client)
    all_results = {}

    for q in queries:
        results = retrieve(q, top_k=top_k)
        for r in results:
            # Keep highest score if same chunk retrieved multiple times
            if r["text"] not in all_results or r["score"] > all_results[r["text"]]["score"]:
                all_results[r["text"]] = r

    return sorted(all_results.values(), key=lambda x: -x["score"])[:top_k]
```

---

## Evaluating Retrieval Quality: Recall@k, MRR, and NDCG

You cannot tune chunk size, `top_k`, `alpha`, or a reranker without a number to
optimize against. These three metrics are the standard way to score a retriever
against a labeled set of (query, relevant-document) pairs.

### Recall@k

**Definition:** of all documents that are actually relevant to a query, what fraction
did the retriever return in its top `k` results?

```
Recall@k = |{relevant documents} ∩ {top-k retrieved documents}| / |{relevant documents}|
```

**Worked example.** A query has 4 relevant chunks in the corpus, labeled `R1, R2, R3, R4`.
The retriever's top-5 results, in rank order, are: `[C7, R1, C3, R2, C9]` — only `R1`
and `R2` were found; `R3` and `R4` were missed entirely (perhaps they're in the corpus
but ranked 6th and 40th).

```
Recall@5 = |{R1, R2}| / |{R1, R2, R3, R4}| = 2/4 = 0.50
```

Recall@5 = 0.50 means the system misses half the truly relevant material for this
query — the LLM will confidently generate an answer using only `R1` and `R2` and never
know `R3`/`R4` existed. Recall@k is arguably the most important metric to track because
generation can't recover from a retrieval miss — there's no way to answer with a
document the model never saw.

### Mean Reciprocal Rank (MRR)

**Definition:** for each query, take the reciprocal of the rank of the *first* relevant
document retrieved (rank 1 → RR = 1, rank 2 → RR = 0.5, rank 4 → RR = 0.25, not-found →
RR = 0). Average across all queries in your eval set.

```
MRR = (1/|Q|) · Σ_{q ∈ Q} 1/rank_first_relevant(q)
```

**Worked example.** An eval set of 3 queries:

```
Q1: first relevant chunk retrieved at rank 1  → RR₁ = 1/1 = 1.0000
Q2: first relevant chunk retrieved at rank 4  → RR₂ = 1/4 = 0.2500
Q3: first relevant chunk retrieved at rank 2  → RR₃ = 1/2 = 0.5000

MRR = (1.0000 + 0.2500 + 0.5000) / 3 = 1.7500 / 3 = 0.5833
```

MRR's blind spot: it only cares about the *first* relevant hit, so it's the right
metric for "find me one good passage to answer this" (single-hop factoid QA) but gives
zero extra credit for retrieving 3 more relevant chunks after the first — for those
cases, prefer Recall@k or NDCG@k.

### NDCG@k — Derived From DCG and Ideal DCG

Recall@k and MRR treat relevance as binary. Real retrieval often has **graded**
relevance (a chunk can be perfectly on-topic, partially relevant, or a near-miss).
NDCG (Normalized Discounted Cumulative Gain) handles graded relevance and also rewards
ranking the *most* relevant chunks *higher*, not just anywhere in top-k.

**Step 1 — Cumulative Gain (CG).** If each retrieved document `i` has a graded
relevance score `relᵢ` (say, 0-3), the naive score is just the sum:

```
CG@k = Σ_{i=1}^{k} relᵢ
```

This is a bad metric alone: it's invariant to *order* — a ranking that returns the best
chunk at rank 5 scores identically to one that returns it at rank 1.

**Step 2 — Discounted Cumulative Gain (DCG).** Fix the order-invariance by dividing
each relevance score by a discount that grows with rank, so a hit at rank 10 is worth
much less than the same hit at rank 1. The standard discount is `log₂(i+1)`:

```
DCG@k = Σ_{i=1}^{k} relᵢ / log₂(i + 1)
```

`log₂(i+1)` is chosen (rather than `i` itself) because it discounts gently at first
(rank 1 → divide by `log₂2=1`, rank 2 → divide by `log₂3=1.585`) and only punishes
severely once documents are deep in the list, matching the empirical fact that users
still read positions 2-3 carefully but rarely scroll to position 20.

**Step 3 — Ideal DCG (IDCG).** DCG@k is not comparable across queries because a query
with 5 highly-relevant documents in the corpus can rack up a much bigger DCG than a
query with only 1 relevant document — that's not the retriever's fault. Normalize by
computing the DCG of the *best possible* ranking (sort the true relevance grades
descending and compute DCG on that ideal order):

```
IDCG@k = DCG@k of the relevance grades sorted in descending order
```

**Step 4 — NDCG.** Divide:

```
NDCG@k = DCG@k / IDCG@k          (∈ [0, 1], 1.0 = perfect ranking)
```

### Worked Example — NDCG@5 by Hand

A query retrieves 5 chunks with human-graded relevance (0 = irrelevant, 3 = perfectly
relevant) in this retrieved order:

```
Retrieved order:  rel = [3, 0, 2, 1, 0]
```

**Step 1 — DCG@5** using `relᵢ / log₂(i+1)`:

```
i=1: 3 / log₂(2) = 3 / 1.0000 = 3.0000
i=2: 0 / log₂(3) = 0 / 1.5850 = 0.0000
i=3: 2 / log₂(4) = 2 / 2.0000 = 1.0000
i=4: 1 / log₂(5) = 1 / 2.3219 = 0.4307
i=5: 0 / log₂(6) = 0 / 2.5850 = 0.0000

DCG@5 = 3.0000 + 0.0000 + 1.0000 + 0.4307 + 0.0000 = 4.4307
```

**Step 2 — the ideal order** sorts the same 5 grades descending: `[3, 2, 1, 0, 0]`.

**Step 3 — IDCG@5** on that ideal order:

```
i=1: 3 / log₂(2) = 3 / 1.0000 = 3.0000
i=2: 2 / log₂(3) = 2 / 1.5850 = 1.2619
i=3: 1 / log₂(4) = 1 / 2.0000 = 0.5000
i=4: 0 / log₂(5) = 0
i=5: 0 / log₂(6) = 0

IDCG@5 = 3.0000 + 1.2619 + 0.5000 = 4.7619
```

**Step 4 — NDCG@5:**

```
NDCG@5 = DCG@5 / IDCG@5 = 4.4307 / 4.7619 = 0.9305
```

`0.9305` is close to the ceiling of 1.0 — this ranking is nearly ideal; the only loss
comes from the rank-3 document (`rel=2`) appearing at position 3 instead of position 2,
and the `rel=1` document at position 4 instead of 3. If instead the retriever had
returned the worst possible order `[0, 0, 1, 2, 3]`, DCG@5 would be
`0/1 + 0/1.585 + 1/2 + 2/2.3219 + 3/2.585 = 0 + 0 + 0.5 + 0.8613 + 1.1606 = 2.5219`,
giving `NDCG@5 = 2.5219/4.7619 = 0.5297` — over 40 points lower for the exact same
retrieved set, just in the worst order. This is the property Recall@k cannot see:
Recall@5 would be identical for both orderings, but NDCG correctly penalizes the bad one.

---

## Production RAG Architecture

```
USER QUERY
    ↓
QUERY PREPROCESSING (clean, expand)
    ↓
HYBRID RETRIEVAL (semantic + BM25)
    ↓
RERANKING (cross-encoder)
    ↓
CONTEXT BUILDING (top-k chunks + sources)
    ↓
LLM GENERATION (with grounding instruction)
    ↓
RESPONSE + CITATIONS
```

---

## Failure Modes & Production War Stories

### War Story 1 — Numbered Steps Split Across Chunk Boundaries

**Symptom.** Users asking "how do I reset the device to factory settings" got answers
that started at step 4 of a 7-step procedure, skipping the crucial step 1 ("hold the
power button for 10 seconds before unplugging").

**Root cause.** The installation guide's 7-step list totaled 310 words. `chunk_size=500`
should have kept it in one chunk — but the sentence-splitting regex
`re.split(r'(?<=[.!?]) +', text)` treated each numbered step ("1. Hold the power
button...") as a separate sentence, and the *previous* section (a 260-word
troubleshooting FAQ) had already consumed 260 of the 500-word budget before the
numbered list started. Steps 1-3 (140 words) landed in chunk N; the budget check
`current_length + sentence_len > chunk_size` tripped exactly between step 3 and step 4,
so steps 4-7 (170 words) started chunk N+1 with only `overlap=100` words of the
troubleshooting FAQ carried over — not the missing steps 1-3.

**Diagnosis.** Logged the actual chunk boundaries for the 40 longest documents and
grepped for lines starting with a step number ≥2 with no earlier "1." in the same
chunk — found 6 documents (15%) where a numbered procedure was split mid-list.

**Fix.** Changed the chunker to detect numbered/bulleted lists via regex
(`^\s*\d+\.\s`) and never split inside one — if a detected list would exceed
`chunk_size`, the whole list becomes its own chunk regardless of size, capped at 2x
`chunk_size` (1000 words) as a hard ceiling.

### War Story 2 — Embedding Model Mismatch Between Index-Time and Query-Time

**Symptom.** Median top-1 retrieval similarity score dropped from **0.62 to 0.14**
overnight with zero code changes to the retrieval logic itself, and answer quality
collapsed — the model started saying "I don't have information about this" for
questions it had answered correctly the day before.

**Root cause.** A dependency-pinning update (`sentence-transformers` bumped a
transitive dependency) silently changed tokenizer defaults in the query-serving
container, while the batch reindexing job — running in a different Docker image that
hadn't been rebuilt — still used the old tokenizer config. Both sides still produced
384-dimensional vectors (so no shape error was raised), but the *learned geometry* was
different enough that cosine similarities between a query embedded with the new
tokenizer and a corpus embedded with the old one clustered around 0.10-0.20 instead of
the expected 0.4-0.7 range for genuinely relevant pairs.

**Diagnosis.** Plotted a histogram of top-1 similarity scores across 500 recent
production queries; a single low peak at ~0.14 (versus the historical baseline peak at
~0.62) was the tell — a real ranking degradation shows up as a compressed/shifted score
distribution, not just "lower answers."

**Fix.** Pinned the embedding model version + tokenizer hash as metadata stored
alongside every vector in the collection (`{"embed_model": "all-MiniLM-L6-v2",
"embed_model_sha": "9c3f...", "indexed_at": "2026-02-14"}`), and added a startup check
that refuses to serve queries if the query-time embedding model's hash doesn't match
the majority hash in the collection's stored metadata. Then re-embedded the full
corpus (48,000 chunks, ~4 minutes on a single A10 GPU) with the corrected tokenizer.

### War Story 3 — Stale Index After a Silent Reindex Failure

**Symptom.** A pricing page was updated on 2026-03-01 (price changed from $49/mo to
$79/mo), but the RAG assistant kept quoting "$49/mo" to users for 11 days until a
customer complained about a quote mismatch.

**Root cause.** The nightly reindex cron job upserted changed pages by `chunk_id`, but
a change to the CMS's slug-generation logic caused `chunk_id`s for 3,400 chunks (11% of
the 31,000-chunk corpus) to be computed inconsistently between runs — the job
"succeeded" (exit code 0, no exception) but was silently creating *new* chunk IDs
instead of upserting the *existing* ones, leaving 3,400 stale embeddings live in the
collection at their original IDs, never overwritten, while duplicates piled up under
new IDs. The retriever had no way to know which of two vectors for "similar" text was
current.

**Diagnosis.** Ran `collection.count()` daily and noticed it climbing (31,000 → 34,400
over 11 days) when the source corpus had a net-neutral document count that week —
growing vector count with a flat document count is the signature of a broken
upsert/dedup path, not real content growth.

**Fix.** Made `chunk_id` a hash of `(source_path, chunk_index, sha256(chunk_text))`
instead of a slug-derived string, so identical content always maps to the same ID and
changed content always maps to a *new* ID — paired with a cleanup step that deletes any
chunk ID for a given `source_path` that wasn't touched in the current run's ID set.

### War Story 4 — Near-Duplicate Chunks Crowding Out Diverse Results

**Symptom.** For the query "what's the refund policy for annual plans," 4 of the top-5
retrieved chunks were near-identical text from the same FAQ paragraph (cosine
similarities 0.91, 0.92, 0.93, 0.93), while the one chunk that actually described the
annual-plan-specific exception (cosine similarity 0.85) was ranked 6th and never made
it into the prompt.

**Root cause.** `chunk_size=100` words with `overlap=80` words (80% overlap, chosen to
"maximize context preservation") meant consecutive chunks differed by only 20 words out
of 100 — nearly identical embeddings, exactly like the near-duplicate worked example
above (cosine ≈ 0.99 between adjacent chunks). Standard top-k-by-score retrieval has no
mechanism to penalize redundancy, so 4 near-duplicates of the generic refund policy
outscored the 1 chunk that was topically distinct but slightly less similar to the raw
query string.

**Diagnosis.** For a sample of 50 queries, computed the number of *distinct source
paragraphs* represented in the top-5 (not just distinct chunk IDs) — median was 2.1
distinct paragraphs per 5 chunks, meaning on average the top-5 was carrying less than
half the information diversity its size implied.

**Fix.** Reduced overlap from 80 to 15 words (15% of `chunk_size=100`), and added
Maximal Marginal Relevance re-ranking: after retrieving the top 20 by cosine
similarity, greedily select each next chunk to maximize
`λ·sim(query, chunk) - (1-λ)·max_j sim(chunk, already_selected_j)` with `λ=0.7`, which
explicitly penalizes picking a chunk too similar to one already selected.

### War Story 5 — Context Window Overflow Silently Truncating Retrieved Chunks

**Symptom.** Increasing `top_k` from 5 to 10 (to improve Recall@k, which went from 0.71
to 0.89 in offline eval) made *live* answer quality get worse, not better, and roughly
1 in 8 production requests returned a response cut off mid-word.

**Root cause.** 10 chunks at ~500 words each ≈ 5,000 words ≈ 6,650 tokens (English
averages ~1.33 tokens/word), plus a ~300-token system prompt and a ~50-token question =
**~7,000 input tokens**. The model's context window was 8,192 tokens, and `max_tokens`
(the *output* budget) was set to 2,048 — but `max_tokens` is reserved from the *same*
8,192-token budget in some client configurations, leaving only `8192 - 2048 = 6,144`
tokens available for input. `7,000 > 6,144`, so the client library was silently
truncating the *end* of the prompt (the question and grounding instructions, appended
after the context) to fit, and the model was reading 10 chunks of context with no
question attached, producing near-random completions.

**Diagnosis.** Logged `response.usage.input_tokens` alongside the token count computed
independently via `tiktoken` before sending — found the two diverged by exactly the
truncated amount on failing requests, confirming client-side truncation rather than a
model-side issue.

**Fix.** Computed a token budget explicitly (`max_input_tokens = context_window -
max_output_tokens - safety_margin`) and greedily added retrieved chunks to the prompt
in score order only while `running_token_count + chunk_tokens ≤ max_input_tokens`,
dropping (not silently truncating) any chunk that would overflow, and logging a warning
with the count of dropped chunks so `top_k=10` degrades gracefully to whatever fits
(e.g. 8 chunks) instead of corrupting the prompt structure.

---

## Summary

- RAG = retrieve relevant context + augment prompt + generate grounded answer
- Chunking strategy matters: 300-600 words, 10-20% overlap, split on sentence boundaries
- ChromaDB: free, local vector database for development and medium scale
- Retrieval quality matters more than generation quality — good retrieval → good answers
- Hybrid search (BM25 + semantic) beats pure semantic for most use cases
- Reranking: cheap bi-encoder retrieval followed by expensive cross-encoder reranking

---

## Check Your Understanding — Q&A

### Q1. Why do RAG systems chunk documents instead of indexing whole documents?

**Answer:** (1) Most embedding models have a maximum input length (512 tokens for MiniLM,
8192 for OpenAI ada-002). Long documents get truncated. (2) A whole document embedding
averages all topics — it may not be similar to a specific question about one section.
A chunk focused on one topic has higher cosine similarity to questions about that topic.
(3) Retrieved chunks are inserted into the prompt — LLMs have context length limits.
Inserting 5 focused chunks (2500 words) works; inserting 5 whole documents doesn't.

---

### Q2. The RAG system answers confidently but incorrectly. What's wrong?

**Answer:** Likely two possibilities: (1) The model is using its parametric memory (training
data) instead of the retrieved context. Fix: strengthen the system prompt — "Answer ONLY
based on the provided context. If not in context, say you don't know." Set temperature=0.
(2) Wrong chunks were retrieved (retrieval failure). Debug: print the retrieved chunks.
If they don't contain the answer, improve chunking (smaller chunks, better overlap) or
try hybrid search. Hallucination in RAG is usually a retrieval failure, not a generation failure.

---

### Q3. Users report that answers cut off mid-sentence sometimes. What's causing this?

**Answer:** The `max_tokens` limit is being hit. The model's response is truncated when
it reaches the token budget. Fix: increase `max_tokens`, or monitor `response.stop_reason`
— if it's `max_tokens` (not `end_turn`), you know truncation occurred. Also check that
retrieved context + question isn't consuming most of the model's context window, leaving
little room for generation. Track: `input_tokens + max_tokens ≤ model_context_length`.

---

### Q4. How does the retrieval step in RAG differ from traditional keyword search?

**Answer:** Traditional keyword search (like BM25/Elasticsearch) finds documents that
contain the exact words from the query. Semantic retrieval finds documents that are
semantically similar even with different words. Query "how do I configure the DB"
→ keyword search finds chunks containing "configure" and "DB"; semantic search also
finds "setting up a database connection" even with zero word overlap. This is why
hybrid search (both methods combined) typically outperforms either alone.

---

## Interview-Level Drills

### Drill 1. Derive why cosine similarity is invariant to vector magnitude — and explain a case in RAG where that invariance is actually a bug.

**Answer:** From the derivation `cos(θ) = (a·b)/(|a||b|)`, scaling `a` by any positive
constant `k` gives `cos(θ)_new = (ka·b)/(|ka||b|) = k(a·b)/(k|a||b|) = (a·b)/(|a||b|)` —
the `k` cancels exactly, so magnitude carries zero information under cosine similarity.
This is a feature when embedding models encode meaning in direction and use magnitude
for something else (or nothing) — two chunks that say the same thing with different
verbosity should still match. It becomes a bug when magnitude *does* carry signal: some
embedding models produce lower-magnitude vectors for out-of-distribution or
low-confidence inputs (e.g. text in an unexpected language, or gibberish OCR output).
Cosine similarity will happily report a "0.85 similarity" between a garbled OCR chunk
(embedding norm 0.3, essentially noise) and a real query, because the *direction* of
noise can coincidentally align with the query direction even though the *magnitude* —
which cosine discards — would have told you the embedding was low-confidence. Teams
that need this signal switch to (or additionally track) dot-product or Euclidean
distance search, which do NOT normalize away magnitude.

---

### Drill 2. Why does naive, single-shot RAG fail on multi-hop questions like "What is the 2025 revenue of the company that acquired the startup founded by Jane Doe's college roommate?"

**Answer:** Single-shot RAG embeds the *entire question* once and retrieves chunks
similar to that whole-question embedding. But the answer requires chaining four
separate facts across four different documents: (1) who is Jane Doe's college roommate,
(2) what startup did they found, (3) what company acquired that startup, (4) what was
that acquirer's 2025 revenue. A single embedding of the full question is dominated by
its most salient terms — in practice it retrieves chunks about "2025 revenue" and
"acquisition" in general, with cosine similarity to the *actual* required document (say,
an obscure bio of Jane Doe's roommate) typically in the 0.2-0.3 range, far below the
0.6+ needed to surface in top-5. Even if the model retrieves the acquirer's revenue
document, it has no way to know *which* acquirer is relevant without first resolving
steps 1-3. The fix is iterative/agentic retrieval: retrieve for sub-question 1, extract
the roommate's name, retrieve again for sub-question 2 using that name as a new query,
and so on — 4 retrieval calls instead of 1, each with a narrow, high-precision query
instead of one diffuse query trying to do everything at once.

---

### Drill 3. Your corpus grows from 10,000 documents to 10,000,000 documents (1000x). What breaks first, and what has to change?

**Answer:** Do the arithmetic: at 384 dimensions and 4 bytes/float32, raw vector
storage alone goes from `10,000 × 384 × 4 bytes = 15.36 MB` to
`10,000,000 × 384 × 4 bytes = 15.36 GB` — still fits in RAM on a large instance, but an
HNSW index typically adds 1.5-2x overhead for the graph structure (edges per node,
typically M=16-64), pushing real memory to 23-31 GB just for the index, before query
traffic or the embedding model itself. At 10K documents, brute-force cosine similarity
(`O(N·d)` per query = `10,000 × 384 ≈ 3.84M` multiply-adds) runs in low single-digit
milliseconds — fine to skip approximate search entirely. At 10M documents, brute force
is `1000×` that (`3.84B` multiply-adds per query), pushing latency into hundreds of
milliseconds to seconds — you're now forced onto an approximate nearest-neighbor index
(HNSW, IVF-PQ) and must accept a recall/latency tradeoff (e.g. 95% recall@10 instead of
100%, in exchange for 10-20ms queries). ChromaDB's default single-node persistent
client, fine at 10K-1M vectors, becomes a bottleneck around single-digit millions; teams
typically migrate to a sharded/distributed vector store (Pinecone, Weaviate, Qdrant
cluster mode, or a custom-sharded FAISS setup) and start prefiltering by metadata
(department, date range) before the vector search to shrink the effective search space
back down.

---

### Drill 4. What's the first thing you check if retrieval quality suddenly drops in production?

**Answer:** In order: (1) Check the embedding model version/hash used at query time
against what's recorded in the index metadata — a silent model or tokenizer mismatch
(War Story 2 above) produces exactly this symptom and is the single most common root
cause. (2) Check index freshness — run `collection.count()` and compare growth rate
against expected document ingestion rate; a flat or unexpectedly-growing count signals
a broken reindex/upsert job. (3) Pull 20-30 recent failing queries and manually inspect
their top-5 retrieved chunks — if the *right* chunk is in the corpus but ranked low or
missing, it's a retrieval algorithm issue (chunking, embedding); if the right chunk
isn't in the corpus at all, it's an ingestion/coverage gap. (4) Check for a traffic-mix
change — if a new class of queries (e.g. multi-hop, or queries in a new language) is
now a larger fraction of traffic, average retrieval metrics can drop even though nothing
in the pipeline itself changed. Step (1) alone catches a large fraction of "it worked
yesterday" incidents because it's a silent, non-crashing failure mode.

---

### Drill 5. Derive Mean Reciprocal Rank, and explain precisely what information it throws away compared to Recall@k or NDCG.

**Answer:** MRR is defined as `MRR = (1/|Q|)·Σ_q 1/rank_first_relevant(q)`, i.e. for
each query find the rank of the *first* document that is actually relevant, take its
reciprocal, and average across queries — a hit at rank 1 contributes 1.0, at rank 2
contributes 0.5, at rank 10 contributes 0.1, and a total miss contributes 0. The
information it throws away: once the first relevant document is found, MRR stops
looking — a query where ranks 1, 2, and 3 are ALL relevant scores identically (RR=1.0)
to a query where only rank 1 is relevant and ranks 2-5 are noise. For RAG, where the
LLM often benefits from seeing *multiple* corroborating or complementary chunks (not
just one), MRR alone can validate a retriever that's actually starving the generator of
supporting context beyond the first hit. Recall@k fixes this by counting ALL relevant
hits in top-k, and NDCG@k goes further by also weighting *how relevant* each hit is and
*where* it ranks — use MRR only when the downstream task is genuinely single-fact
lookup (e.g. "find the one FAQ that answers this"), and prefer Recall@k/NDCG@k for RAG
systems that synthesize an answer from multiple chunks.

---

### Drill 6. Why can increasing `top_k` (retrieving more chunks) sometimes *decrease* answer quality even when it increases Recall@k?

**Answer:** Two independent mechanisms. First, the "lost in the middle" effect,
documented empirically across long-context LLM evaluations: models attend most
reliably to information near the *start* and *end* of the context window, with
measurably worse recall for facts buried in the middle — so a relevant chunk correctly
retrieved at position 6 of 10 can be effectively invisible to the model even though it
technically "saw" it, whereas at position 1 of 5 it would have been used. Second,
distractor dilution: each additional retrieved chunk is additional plausible-sounding
but potentially off-target text competing for the model's attention and prompt real
estate; going from `top_k=5` to `top_k=10` on a corpus with many near-duplicate or
tangentially-related chunks (War Story 4) can mean the extra 5 slots are filled with
redundant or marginally-relevant material rather than genuinely new information, raising
Recall@k (more relevant chunks technically present) while lowering effective precision
and confusing generation with contradictory or repetitive framing of the same fact. The
practical fix is not "always maximize top_k" but "maximize top_k subject to a diversity
constraint (MMR) and a token budget (War Story 5), and empirically sweep top_k against
end-to-end answer-correctness — not just Recall@k — since Recall@k and final answer
quality can diverge exactly in this way."

---

## Hands-On Practice Tasks

### Task — Apply This Lesson's Key Skill Right Now

The code in this lesson teaches you the concept. Now do the hard part:

**Run every code example in this lesson** on your machine. Don't just read — type and run.

**The Single Most Important Exercise for This Lesson:**

Pick the most complex code example in this lesson. Do the following in order:
1. Run it as-is and confirm you get the expected output
2. Modify ONE thing (a hyperparameter, a model size, a data transformation)
3. Re-run and observe what changed. Write down in a notebook: what changed, why
4. Try to break it — introduce a shape bug, wrong loss, missing step. Read the error.
5. Fix it without looking at the original — use the error message to guide you

**Why this works:** The top 1% encounter more errors than anyone else — and they fix them faster.
Every error you debug is a permanent memory: "this error means that." There is no shortcut.

## What Top 1% Engineers Know

**The gap between knowing and doing is enormous.**

Reading this lesson and running the examples puts you in the top 20% — most engineers
only read documentation and copy-paste. Running the examples with modifications puts you
in the top 10%. Writing the key algorithm from memory puts you in the top 5%.
Building a complete project from scratch puts you in the top 1%.

**The formula is simple:**
- Read the concept once to understand
- Run the code to see it work
- Modify the code to deepen understanding
- Rebuild from scratch to cement it
- Apply to a new problem to master it
