# Lesson 23 — Vector Databases: Pinecone, Chroma, pgvector

## Goal
Understand vector databases — the infrastructure layer that makes semantic search
and RAG work at scale. Know when to use each option and how to operate them correctly.

## Prerequisites
Lesson 21 — Embeddings, Lesson 22 — LLM APIs

## After This Lesson You Will Be Able To
- Compare vector database options and choose the right one for your use case
- Use ChromaDB for local/small-scale, Pinecone for production at scale
- Add vector search to a PostgreSQL database with pgvector
- Optimize retrieval performance and understand ANN algorithms

---

## Why a Dedicated Vector Database?

Regular databases store text and numbers. Vector databases are optimized for:

```
WHAT THEY DO:
  Store millions/billions of high-dimensional vectors
  Find K nearest neighbors in milliseconds via Approximate Nearest Neighbor (ANN)
  Filter by metadata alongside vector similarity

REGULAR DATABASE FOR NEAREST NEIGHBOR:
  SELECT * FROM embeddings
  ORDER BY cosine_similarity(embedding, query_embedding) DESC
  LIMIT 10;
  → Computes distance to EVERY vector → O(n) per query → too slow for >100K vectors

VECTOR DATABASE:
  Uses ANN index (HNSW, IVF, etc.)
  → O(log n) query → milliseconds for 100M+ vectors
```

---

## What "Similarity" Actually Computes — By Hand

Before any database syntax, ground the three metrics you'll see everywhere
(`cosine`, `L2`/Euclidean, dot product) on two tiny 3-dimensional "embeddings" —
the same arithmetic HNSW and pgvector run billions of times per second, just at
a size you can check with a calculator.

```
query   = [1.0, 2.0, 0.0]     ("a search about cats")
doc_A   = [2.0, 4.0, 0.0]     ("an article about cats" — same direction, different length)
doc_B   = [0.0, 0.0, 3.0]     ("an article about tractors" — unrelated)

COSINE SIMILARITY = dot(a,b) / (‖a‖ × ‖b‖)   — measures ANGLE only, ignores length
  dot(query, doc_A) = 1×2 + 2×4 + 0×0 = 10
  ‖query‖ = √(1²+2²+0²) = √5 ≈ 2.236      ‖doc_A‖ = √(2²+4²+0²) = √20 ≈ 4.472
  cos_sim(query, doc_A) = 10 / (2.236 × 4.472) = 10 / 10.0 = 1.000   ← identical direction!

  dot(query, doc_B) = 1×0 + 2×0 + 0×3 = 0
  cos_sim(query, doc_B) = 0 / (2.236 × 3.0) = 0.000                  ← completely unrelated

L2 (EUCLIDEAN) DISTANCE = ‖a - b‖   — measures actual straight-line distance
  L2(query, doc_A) = √((1-2)²+(2-4)²+(0-0)²) = √(1+4+0) = √5 ≈ 2.236
  L2(query, doc_B) = √((1-0)²+(2-0)²+(0-3)²) = √(1+4+9) = √14 ≈ 3.742
```

**The important surprise:** `doc_A` scores a *perfect* 1.0 on cosine similarity
with the query (same direction) despite being twice as far away in raw L2
distance (2.236, not 0). This is exactly why embedding models are almost always
paired with **cosine** similarity, not L2 — what matters semantically is the
*direction* a text embeds to, not the magnitude of its vector. `<=>` in the
pgvector queries below is this exact cosine formula; `<->` is L2; `<#>` is the
plain, un-normalized dot product.

```python
import numpy as np
query, doc_A, doc_B = np.array([1,2,0]), np.array([2,4,0]), np.array([0,0,3])

cos = lambda a, b: np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
print(cos(query, doc_A), cos(query, doc_B))      # 1.000  0.000 — matches by hand
print(np.linalg.norm(query - doc_A))              # 2.236 — L2 distance, matches by hand
```

---

## Option 1: ChromaDB — Local Development

```python
import chromadb
from sentence_transformers import SentenceTransformer

# Ephemeral (in-memory, lost on restart)
client = chromadb.Client()

# Persistent (saved to disk)
client = chromadb.PersistentClient(path="./my_chroma_db")

# Create a collection
collection = client.get_or_create_collection(
    name="my_documents",
    metadata={"hnsw:space": "cosine"}   # similarity metric
)

# Add documents (Chroma can embed them for you)
embed_fn = chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)
collection = client.get_or_create_collection(
    name="my_docs_v2",
    embedding_function=embed_fn
)

# Add with automatic embedding
collection.add(
    documents=["Machine learning is about patterns", "Docker containers are lightweight"],
    ids=["doc1", "doc2"],
    metadatas=[{"category": "ml"}, {"category": "devops"}]
)

# Query
results = collection.query(
    query_texts=["neural networks"],   # auto-embedded
    n_results=3,
    where={"category": "ml"}           # metadata filter
)
print(results['documents'])

# CRUD operations
collection.update(ids=["doc1"], documents=["Updated text"])
collection.delete(ids=["doc1"])
print(f"Total docs: {collection.count()}")
```

**ChromaDB best for:**
- Development and prototyping
- Small-medium datasets (<1M vectors)
- Single-machine deployment
- No cloud dependency required

---

## Option 2: Pinecone — Production at Scale

```python
from pinecone import Pinecone, ServerlessSpec

pc = Pinecone(api_key="YOUR_PINECONE_API_KEY")

# Create index
if "my-index" not in pc.list_indexes().names():
    pc.create_index(
        name="my-index",
        dimension=1536,         # must match your embedding model output
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

index = pc.Index("my-index")

# Upsert vectors (create or update)
from openai import OpenAI
openai = OpenAI()

def get_embeddings(texts):
    response = openai.embeddings.create(
        model="text-embedding-3-small",
        input=texts
    )
    return [item.embedding for item in response.data]

# Upsert in batches (recommended: batch_size=100)
documents = [
    {"id": "doc1", "text": "Python is versatile", "category": "programming"},
    {"id": "doc2", "text": "JavaScript runs in browsers", "category": "programming"},
    {"id": "doc3", "text": "I love pizza", "category": "food"},
]

batch_size = 100
for i in range(0, len(documents), batch_size):
    batch = documents[i:i+batch_size]
    texts = [d["text"] for d in batch]
    embeddings = get_embeddings(texts)

    vectors = [
        {
            "id": doc["id"],
            "values": emb,
            "metadata": {"text": doc["text"], "category": doc["category"]}
        }
        for doc, emb in zip(batch, embeddings)
    ]
    index.upsert(vectors=vectors)

print(index.describe_index_stats())
# {"dimension": 1536, "total_vector_count": 3, ...}

# Query
query_text = "programming languages"
query_emb   = get_embeddings([query_text])[0]

results = index.query(
    vector=query_emb,
    top_k=3,
    filter={"category": {"$eq": "programming"}},  # metadata filter
    include_metadata=True
)

for match in results.matches:
    print(f"[{match.score:.3f}] {match.metadata['text']}")
```

**Pinecone best for:**
- Production workloads at scale (1M+ vectors)
- Managed, serverless, no infrastructure to maintain
- High availability requirements
- Teams that don't want to manage vector DB infrastructure

---

## Option 3: pgvector — Postgres Extension

Add vector search directly to your existing PostgreSQL database:

```sql
-- Install extension (once)
CREATE EXTENSION IF NOT EXISTS vector;

-- Create table with vector column
CREATE TABLE documents (
    id SERIAL PRIMARY KEY,
    content TEXT NOT NULL,
    embedding vector(1536),     -- dimension matches your embedding model
    category TEXT,
    created_at TIMESTAMP DEFAULT NOW()
);

-- Create HNSW index (faster queries, slower builds)
CREATE INDEX ON documents
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

-- Or IVFFlat index (faster builds, slightly slower queries)
CREATE INDEX ON documents
USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 100);

-- Insert with embedding
INSERT INTO documents (content, embedding, category)
VALUES ('Machine learning is about patterns',
        '[0.1, 0.2, ..., 0.3]'::vector,
        'ml');

-- Semantic search
SELECT id, content, 1 - (embedding <=> '[...]'::vector) AS similarity
FROM documents
WHERE category = 'ml'                            -- metadata filter
ORDER BY embedding <=> '[...]'::vector           -- cosine distance sort
LIMIT 10;

-- <=> cosine distance, <-> L2 distance, <#> inner product
```

```python
import psycopg2
import numpy as np

def pgvector_search(query_embedding, category=None, top_k=5):
    conn = psycopg2.connect("postgresql://user:pass@localhost/mydb")
    cur  = conn.cursor()

    emb_list = query_embedding.tolist()

    if category:
        cur.execute("""
            SELECT id, content, 1 - (embedding <=> %s::vector) AS similarity
            FROM documents
            WHERE category = %s
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """, (str(emb_list), category, str(emb_list), top_k))
    else:
        cur.execute("""
            SELECT id, content, 1 - (embedding <=> %s::vector) AS similarity
            FROM documents
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """, (str(emb_list), str(emb_list), top_k))

    results = cur.fetchall()
    conn.close()
    return results
```

**pgvector best for:**
- You're already running PostgreSQL and want to add vector search
- Combining vector search with complex SQL queries and joins
- ACID transactions alongside vector operations
- Small to medium scale (works well up to ~1M vectors with proper indexing)

---

## ANN Algorithms — How Vector DBs Are Fast

```
BRUTE FORCE (exact nearest neighbor):
  Compare query to every vector → O(n) → too slow for large datasets

HNSW (Hierarchical Navigable Small World):
  Build a multi-layer graph of vectors
  Query: start at top layer, greedily navigate to nearest neighbor, descend
  Trade-off: higher memory usage, faster queries, best for frequent reads
  Used by: ChromaDB, Pinecone, pgvector, Weaviate, Qdrant

IVFFlat (Inverted File with Flat Quantization):
  Cluster vectors (k-means), at query time only search nearest clusters
  Trade-off: lower memory, faster index build, slightly lower recall
  Use: large datasets where you want faster index builds

PARAMETERS TO TUNE:
  HNSW:
    m (16-64): connections per node — higher = better recall, more memory
    ef_construction (64-400): index build quality — higher = better recall, slower build
    ef_search (50-200): query quality — higher = better recall, slower query

  IVFFlat:
    nlist (clusters): √(total_vectors) is a good starting point
    nprobe (clusters to search at query time): higher = better recall, slower
```

---

## Choosing the Right Vector Database

| Database | Best For | Scale | Cost | Complexity |
|---|---|---|---|---|
| ChromaDB | Dev, prototyping, local | <1M | Free | Very low |
| Pinecone | Production, scale | Billions | $$$ | Low (managed) |
| pgvector | Existing Postgres, SQL | <50M | DB cost | Low (extension) |
| Weaviate | Complex queries, multi-modal | Large | $$$ | Medium |
| Qdrant | High performance, open source | Large | Free/$$$ | Medium |
| Milvus | Enterprise, massive scale | Billions | Free/$$$ | High |

---

## Summary

- Vector databases: optimized storage + ANN search for high-dimensional vectors
- ChromaDB: best for development — simple, local, free
- Pinecone: best for production scale — managed, serverless, expensive
- pgvector: best if you're already on PostgreSQL — SQL + vectors together
- HNSW: fastest queries, more memory; IVFFlat: faster builds, large datasets
- Always include metadata filtering — pure vector search often isn't enough

---

## Check Your Understanding — Q&A

### Q1. You have 500K product descriptions to index for semantic search. Which vector database and embedding model would you choose for a production API serving 1000 QPS?

**Answer:** Pinecone (serverless, handles 1000 QPS with auto-scaling) or Qdrant (self-hosted
for cost control). For embeddings: text-embedding-3-small (1536 dims, fast, good quality)
or all-mpnet-base-v2 (768 dims, local/free). At 1000 QPS, local embedding inference needs
a GPU or multiple CPU workers — API embeddings add latency. Embed at index time (precomputed),
only embed queries at runtime. Use HNSW index for fast query performance.

---

### Q2. pgvector slows down dramatically after you insert 5M vectors. What do you check?

**Answer:** (1) Verify the index exists: `\d documents` — look for the hnsw or ivfflat index.
New rows added after index creation need `VACUUM` to be indexed. (2) Run `ANALYZE documents`
to update query planner statistics. (3) Increase `ef_search` for HNSW or `nprobe` for IVFFlat
if recall is also degraded. (4) Check if index was created with insufficient `lists` for IVFFlat
(should be ~√total_vectors). (5) Consider increasing `work_mem` for the query session —
vector operations benefit from more memory.

---

### Q3. You need to search for products by semantic similarity AND filter by price range AND category. How does your vector database handle this?

**Answer:** Most vector databases support pre-filtering (apply metadata filter first, then
vector search within results) or post-filtering (vector search first, then filter).
Pre-filtering: faster but can miss relevant results if the filtered subset is small.
Post-filtering: searches more vectors but may need to retrieve more than top_k to get
k results after filtering. In Pinecone/Chroma: use `filter={"price": {"$gte": 10, "$lte": 100}, "category": "electronics"}`.
For complex multi-field filters at scale, pgvector + SQL is often more flexible.

---

### Q4. What is the recall tradeoff in ANN search and why does it matter?

**Answer:** ANN (Approximate Nearest Neighbor) doesn't guarantee finding the true K nearest
neighbors — it finds approximate nearest neighbors. Recall is the fraction of true nearest
neighbors found: recall=0.95 means ANN finds 95% of the true top-10, missing ~5%.
It matters because missed results mean relevant items don't appear in search results.
Higher recall → slower query (search more neighbors), more memory. Lower recall → faster
query, some misses. For RAG, missing 5% of chunks is usually acceptable. For fraud detection
or medical use, you may need recall=0.999. Tune ef_search/nprobe based on your recall needs.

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
