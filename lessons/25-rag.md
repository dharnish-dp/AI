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
