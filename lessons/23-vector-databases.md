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

## Recall@k and Precision@k — Deriving the Metric That Defines "Approximate"

Every ANN algorithm sacrifices something for speed. The metric that quantifies exactly
what you sacrificed is **recall@k**:

```
recall@k = |retrieved_topk ∩ true_topk| / |true_topk|

  true_topk      = the k nearest vectors to the query under EXACT (brute-force) search
  retrieved_topk = the k vectors your ANN index actually returned
  ∩              = set intersection — vectors that appear in BOTH lists
  |...|          = set size (a count)

recall@k = 1.0  → the ANN index found every single one of the true top-k (no misses)
recall@k = 0.6  → the ANN index found only 60% of the true top-k; 40% were wrong/missing
```

precision@k (the sibling metric) divides by what you *retrieved* instead of what was
*true*:

```
precision@k = |retrieved_topk ∩ true_topk| / |retrieved_topk|
```

When you retrieve exactly k items, `|retrieved_topk| = |true_topk| = k`, so
recall@k and precision@k are numerically identical — this is why most vector-DB
literature only reports "recall@k." They diverge once you **overfetch** (retrieve
more candidates than k, e.g. for post-filtering — see Failure Mode #4 below).

**Worked example — 8 vectors in 2D, brute-force ground truth vs. an approximate result**

```
Dataset (2D "embeddings," small enough to check by hand):
  v1 = (1, 1)     v2 = (2, 2)     v3 = (5, 5)     v4 = (1, 5)
  v5 = (5, 1)     v6 = (3, 3)     v7 = (0, 4)     v8 = (4, 0)

Query: q = (2, 3)

Step 1 — compute L2 distance from q to every vector (brute force, exact):
  d(q,v1) = √((2-1)² + (3-1)²) = √(1+4)  = √5  ≈ 2.236
  d(q,v2) = √((2-2)² + (3-2)²) = √(0+1)  = √1  = 1.000
  d(q,v3) = √((2-5)² + (3-5)²) = √(9+4)  = √13 ≈ 3.606
  d(q,v4) = √((2-1)² + (3-5)²) = √(1+4)  = √5  ≈ 2.236
  d(q,v5) = √((2-5)² + (3-1)²) = √(9+4)  = √13 ≈ 3.606
  d(q,v6) = √((2-3)² + (3-3)²) = √(1+0)  = √1  = 1.000
  d(q,v7) = √((2-0)² + (3-4)²) = √(4+1)  = √5  ≈ 2.236
  d(q,v8) = √((2-4)² + (3-0)²) = √(4+9)  = √13 ≈ 3.606

Step 2 — rank ascending (nearest first), breaking ties by id:
  1. v2 (1.000)   2. v6 (1.000)   3. v1 (2.236)   4. v4 (2.236)   5. v7 (2.236)
  6. v3 (3.606)   7. v5 (3.606)   8. v8 (3.606)

  → true_top3 = {v2, v6, v1}      (the EXACT answer — this is what brute force returns)

Step 3 — an ANN index (say, HNSW with ef_search set too low) greedily explores the
graph, reaches the (1.000)-tier correctly, but at the tied 2.236-tier its greedy walk
happens to visit v4 before v1 and stops after 3 results:
  retrieved_top3 = {v2, v6, v4}

Step 4 — apply the formula:
  intersection = {v2, v6, v4} ∩ {v2, v6, v1} = {v2, v6}     → |intersection| = 2
  recall@3     = 2 / 3 ≈ 0.667
  precision@3  = 2 / 3 ≈ 0.667     (identical here because |retrieved| = |true| = k = 3)
```

recall@3 = 0.667 means the index missed 1 of the 3 truly-nearest vectors — exactly
the kind of error `ef_search` (HNSW) or `nprobe` (IVF) controls, and exactly what
"95% recall" means in a vendor's benchmark table: run this same procedure over
thousands of queries and average the per-query recall@k.

```python
def recall_at_k(retrieved_ids: set, true_ids: set) -> float:
    return len(retrieved_ids & true_ids) / len(true_ids)

true_top3   = {"v2", "v6", "v1"}
approx_top3 = {"v2", "v6", "v4"}
print(recall_at_k(approx_top3, true_top3))   # 0.667 — matches the hand computation
```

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

## Deriving Why HNSW and IVF Are Fast — and What Product Quantization Buys You

**HNSW's O(log N) search — the skip-list analogy, derived**

HNSW stacks multiple layers of the same graph, each layer sparser than the one below:

```
Layer 2 (sparsest):     v2 -------------------- v7
                         |                        |
Layer 1 (medium):       v2 ---- v5 ---- v6 ----- v7
                         |        |       |        |
Layer 0 (every vector): v1-v2-v3-v4-v5-v6-v7-v8-v9-v10...
```

This is the exact structure of a **skip list**: top layers let you skip over large
swaths of the data in a few hops, then you drop down a layer and refine, then drop
down again. In a skip list over N sorted items, each layer roughly halves the
remaining candidates, giving O(log N) total comparisons. HNSW does the same thing in
vector space: at each layer the greedy walk needs only a handful of hops (bounded by
the graph's small-world property — most nodes are reachable from most others in a
small number of steps) before it's near enough to descend a layer. Because the
expected hops per layer is a constant, not a function of N, total work = (hops per
layer) × (number of layers) = **O(log N)**.

**Layer count, derived:** each node connects to `M` neighbors (HNSW's `m` parameter).
The construction rule assigns a node to layer `l+1` with probability `1/M` given it's
already in layer `l`, so the expected number of layers needed to shrink N nodes down
to O(1) nodes at the top is:

```
number_of_layers ≈ log(N) / log(M)

Worked example: N = 1,000,000 vectors, M = 16 (a common HNSW "m" setting)
  layers ≈ ln(1,000,000) / ln(16) = 13.8155 / 2.7726 ≈ 4.98 → 5 layers

Worked example: N = 100,000,000 vectors (100M), M = 16
  layers ≈ ln(100,000,000) / ln(16) = 18.4207 / 2.7726 ≈ 6.65 → 7 layers
```

N grew **100×** (1M → 100M) but the layer count only grew from 5 to 7 — this
sub-linear growth is exactly what O(log N) means in practice: a 100x larger index
costs roughly 2 extra graph layers, not 100x more work per query.

**IVF partition math, derived**

IVF runs k-means with `k` clusters over your N vectors first, then at query time only
searches the `nprobe` clusters whose centroids are closest to the query — skipping
the rest of the dataset entirely.

```
Expected vectors per partition (assuming k-means balances roughly evenly):
  vectors_per_partition ≈ N / k

Fraction of the dataset actually scanned when you search nprobe out of k partitions:
  fraction_scanned ≈ nprobe / k

Worked example: N = 10,000 vectors, k = 100 clusters
  (k ≈ √N is the common heuristic: √10,000 = 100 — this is exactly why "nlist ≈
  √(total_vectors)" appears in the parameters table above)

  vectors_per_partition ≈ 10,000 / 100 = 100 vectors/cluster on average

  nprobe = 1   → fraction_scanned = 1/100   = 1%   → ~100 vectors compared,   lowest recall
  nprobe = 10  → fraction_scanned = 10/100  = 10%  → ~1,000 vectors compared
  nprobe = 50  → fraction_scanned = 50/100  = 50%  → ~5,000 vectors compared
  nprobe = 100 → fraction_scanned = 100/100 = 100% → EVERY vector — back to brute force!

Why recall rises with nprobe: q's true nearest neighbors land in whichever cluster(s)
their centroids are closest to. If q sits near a cluster boundary, its true neighbors
may be split across 2-3 neighboring clusters. nprobe=1 only searches the single
"correct" cluster and misses any neighbor that landed in an adjacent one; each
additional probed cluster (searched in centroid-distance order) recovers more of
those boundary-split neighbors, so recall climbs monotonically with nprobe,
saturating at 100% once nprobe = k (you've re-scanned the whole dataset).
```

`fraction_scanned` **is** your latency multiplier relative to brute force, and it
climbs linearly with `nprobe` while recall climbs and then plateaus — which is why
nprobe = 10-20 out of k = 100 (10-20% scanned) is a common sweet spot, not nprobe=1
or nprobe=100.

**Product Quantization (PQ) compression, derived byte-by-byte**

PQ compresses each vector by splitting its `d` dimensions into `m` sub-vectors, then
replacing each sub-vector with the ID of its nearest of 256 pre-trained centroids
(a k-means codebook per sub-quantizer). 256 = 2⁸, so each sub-vector ID fits in
exactly **1 byte**.

```
original_size_bytes   = d × 4               (d float32 numbers, 4 bytes each)
compressed_size_bytes = m × 1               (m sub-quantizer codes, 1 byte each — 8-bit codes)
compression_ratio     = original_size_bytes / compressed_size_bytes = (d × 4) / m = 4d/m

Worked example — small: d = 128, m = 16 (each sub-vector spans d/m = 8 dimensions)
  original   = 128 × 4  = 512 bytes/vector   (float32)
  compressed = 16 × 1   = 16 bytes/vector    (PQ codes)
  ratio      = 512 / 16 = 32×

Worked example — realistic embedding size: d = 768 (a common sentence-embedding
dimension), m = 96 (each sub-vector spans d/m = 8 dimensions, same granularity)
  original   = 768 × 4 = 3,072 bytes/vector  (float32)
  compressed = 96 × 1  = 96 bytes/vector     (PQ codes)
  ratio      = 3,072 / 96 = 32×

At 10,000,000 vectors:
  uncompressed index: 10,000,000 × 3,072 bytes ≈ 30.72 GB
  PQ-compressed index: 10,000,000 × 96 bytes    ≈ 0.96 GB  (≈ 960 MB)
  → the entire index now fits comfortably in RAM on a single mid-size machine —
    the whole point of PQ: trade a small amount of recall (each sub-vector is now
    approximated by 1-of-256 centroids, not its exact float32 value) for a 32x
    memory reduction that lets you serve billions of vectors without paging to disk.
```

```python
d, m = 768, 96
original_bytes   = d * 4
compressed_bytes = m * 1
print(original_bytes, compressed_bytes, original_bytes / compressed_bytes)
# 3072 96 32.0 — matches the hand computation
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

## Failure Modes & Production War Stories

**1. Rolling reindex serves stale results for 33 minutes**

A team rebuilds their HNSW index nightly to add 10M new product vectors, streaming
inserts at 5,000 vectors/sec: 10,000,000 / 5,000 = 2,000 seconds ≈ **33.3 minutes**
to complete the rebuild. Production traffic runs at 200 QPS throughout. Because the
rebuild wrote to a *new* index and then swapped an alias, but the swap script had a
bug that pointed traffic at the new (partially-built) index immediately instead of
after completion, every query for those 33 minutes searched an index missing up to
10M vectors — an estimated 33.3 × 60 × 200 ≈ **399,600 queries** got incomplete
results with no error thrown (the index still returned k results, just from the old
~90% of the data). **Diagnosis:** recall didn't drop to zero — it silently degraded,
which is why nobody noticed until a customer complained a new product wasn't
searchable. **Fix:** build the new index fully out-of-band, run a smoke-test query
set against it, and only flip the alias after the build reports 100% of the expected
vector count — never point live traffic at an index mid-build.

**2. Embedding dimension mismatch crashes (or silently corrupts) inserts**

An index is created with `dimension=1536` (text-embedding-3-small). Three months
later, a different team upgrades the embedding call to `text-embedding-3-large`
(3072 dims) without updating the index config. Pinecone/pgvector reject the insert
outright (dimension mismatch error) — the *safe* failure. The dangerous version:
someone "fixes" the crash by truncating the 3072-dim vector to its first 1536 values
before insert. That silently inserts vectors carrying only the first half of the
embedding's learned dimensions — cosine similarity computed against these truncated
vectors is no longer measuring the same semantic space the model intended, and
retrieval quality degrades in a way that looks like "the model got worse" rather
than "we truncated 50% of the vector." **Diagnosis:** check `index.describe_index_stats()`
dimension against your current embedding model's output dimension on every deploy.
**Fix:** version your index name with the embedding model (`products-v3-large-3072`),
and add a dimension assertion (`assert len(vec) == expected_dim`) before every upsert.

**3. `ef_search` set too low — recall collapses from ~95% to ~60%**

An index of 5M vectors is built with `ef_construction=64, m=16` and defaults to
`ef_search=10` at query time (a common library default meant for tiny indexes).
Benchmarked recall@10 against brute-force ground truth comes back at ~60% — the
index is missing 4 out of every 10 truly-relevant results. Raising `ef_search` to
128 (12.8x more candidates explored during the greedy search) recovers recall@10 to
~95%, at the cost of query latency rising from ~2ms to ~6ms (3x). **Root cause:**
`ef_search` controls how many candidates the greedy graph walk keeps in its priority
queue before returning — too small a queue means the walk terminates before it's
explored enough of the graph to find the true nearest neighbors, most acutely for
queries landing near cluster boundaries. **Diagnosis:** always benchmark recall@k
against a brute-force baseline on a held-out query sample immediately after any
index or parameter change — don't assume default parameters are safe for your N and
dimension. **Fix:** raise `ef_search` until recall clears your target threshold,
then binary-search downward for the latency budget you can actually afford.

**4. Missing filter pushdown — a 5% selectivity filter can return near-zero results**

A query asks for `top_k=50` semantically similar products, then filters the results
to `category = "clearance"` in application code (post-filtering, not pushed into the
vector search). If clearance items are 5% of the catalog and are semantically
scattered (not clustered together in embedding space), the *expected* number of the
50 retrieved candidates that are also clearance items is:

```
expected_matches = top_k × selectivity = 50 × 0.05 = 2.5

→ you wanted k=10 clearance results but should expect only ~2-3 after filtering —
  a ~75% shortfall, not a bug in the filter, just underfetching before the filter.

Deriving the overfetch needed to reliably get k=10 results after a 5% filter:
  required_topk × selectivity ≥ k
  required_topk ≥ k / selectivity = 10 / 0.05 = 200

→ you must retrieve top_n = 200 candidates (not 50) BEFORE filtering to expect 10
  survivors on average — and because this is a random-ish binomial process, not a
  guarantee, production systems typically overfetch by another 1.5-2x margin
  (e.g. request 300-400) to cover the variance and still hit k=10 on unlucky queries.
```

**Diagnosis:** if filtered result counts are inconsistently below `k` and it
correlates with filter selectivity, you're post-filtering without adjusting `top_k`.
**Fix:** push the filter into the ANN search itself (pre-filtering — supported
natively by Pinecone/Chroma/Qdrant metadata filters, which restrict the graph/cluster
search to only matching vectors) or, if only post-filtering is available, overfetch
by `k/selectivity × safety_margin` before filtering.

**5. IVF cluster imbalance from skewed embedding distributions**

`nlist=100` clusters are built via k-means over 10,000 product vectors, expecting
~100 vectors/cluster on average (10,000/100). But 40% of the catalog is near-duplicate
"phone case" listings that embed into a tight region of vector space — k-means
naturally puts ~4,000 of the 10,000 vectors into a single cluster (40x the expected
size) while the other 99 clusters share the remaining 6,000. Any query landing in the
phone-case cluster with `nprobe=10` now scans that one 4,000-vector cluster plus 9
average ~60-vector clusters ≈ 4,540 vectors instead of the expected ~1,000
(10 × 100) — a 4.5x latency spike for exactly the queries that hit the hot cluster,
while cold-cluster queries stay fast, producing confusing "intermittent slowness"
reports. **Diagnosis:** plot the histogram of vectors-per-cluster after any IVF
build — a heavy-tailed distribution (a few clusters far above N/k) is the signature.
**Fix:** increase `nlist` so each natural sub-topic gets its own cluster (more,
smaller clusters dilutes the hot region), or switch to HNSW for skewed catalogs
since it doesn't rely on balanced partitioning at all.

---

## Summary

- Vector databases: optimized storage + ANN search for high-dimensional vectors
- ChromaDB: best for development — simple, local, free
- Pinecone: best for production scale — managed, serverless, expensive
- pgvector: best if you're already on PostgreSQL — SQL + vectors together
- HNSW: fastest queries, more memory; IVFFlat: faster builds, large datasets
- Always include metadata filtering — pure vector search often isn't enough
- recall@k = |retrieved ∩ true| / |true| — the metric every ANN parameter trades against; raising ef_search/nprobe raises recall, latency pays for it
- HNSW ≈ O(log N) hops via a skip-list-like layered graph; IVF scans a fraction_scanned ≈ nprobe/k of the dataset; PQ compresses vectors ~4d/m× (32x for d=768, m=96) by swapping float32 dims for 1-byte codebook IDs
- Post-filtering after ANN search needs overfetching ~k/selectivity candidates or you silently return fewer than k results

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

## Interview-Level Drills

### D1. Derive why brute-force kNN is O(N·d) per query, and why that stops scaling past a few million vectors.

**Answer:** Each distance computation (cosine, L2, or dot product) between the query
and one stored vector requires touching every one of the `d` dimensions once — d
multiplications and d additions for a dot product, so each comparison is O(d). Doing
this against all N stored vectors means N × O(d) = **O(N·d)** total work per query,
with no shortcuts: brute force must literally examine every vector because it has no
index structure telling it which vectors could *not* possibly be near the query.
Concretely: N=5,000,000 vectors at d=768 means 5,000,000 × 768 ≈ 3.84 billion
multiply-adds per query — at maybe 10 billion FLOPs/sec on a single CPU core, that's
~0.4-1 second per query even before accounting for memory bandwidth (reading
5M × 768 × 4 bytes ≈ 14.7 GB from RAM per query, which dominates in practice). At
1000 QPS that's 3.84 trillion multiply-adds/sec required — no single machine keeps
up, which is exactly why ANN indexes (HNSW, IVF) exist: they turn the "compare
against everyone" O(N·d) into "compare against O(log N) or O(N/k) candidates,"
trading a small, tunable amount of recall for orders-of-magnitude less work.

### D2. Why does increasing `ef_search` in HNSW increase recall but hurt latency? Derive the tradeoff.

**Answer:** `ef_search` sets the size of the candidate priority queue the greedy
graph walk maintains while searching each layer — the walk keeps exploring
neighbors-of-neighbors until it has `ef_search` candidates that look locally
optimal, then returns the best `k` of them. A larger `ef_search` means the walk
tolerates exploring more of the graph before committing to an answer, letting it
escape local optima (a node that looks closest to the query but whose true nearest
neighbors are one more hop away through a different path) — directly raising the
odds the true top-k get discovered, hence higher recall. But every extra candidate
in the queue is an extra distance computation and an extra graph edge traversal:
latency scales roughly linearly with `ef_search` for a fixed graph, which is why the
war story above shows `ef_search: 10 → 128` (12.8x) causing latency `2ms → 6ms` (3x,
sub-linear because much of the 2ms is fixed overhead like network/deserialization,
but the search cost component itself scales close to linearly). The tradeoff curve
has diminishing returns: recall climbs steeply as `ef_search` rises from very low
values, then flattens near ~95-99% while latency keeps climbing — so the practical
tuning goal is finding the "knee" of that curve for your recall target, not
maximizing `ef_search`.

### D3. What's the first thing you'd check if recall degrades right after a reindex?

**Answer:** First, confirm the parameters didn't silently change — a reindex often
resets to library defaults (`ef_construction`, `m`, `nlist`) unless explicitly pinned
in the rebuild script; a config drift from `ef_construction=200` back to a default of
`64` alone can drop recall several points. Second, check the *vector count* the new
index reports (`describe_index_stats()` or `SELECT count(*)`) against the source
data count — a reindex that completed early or dropped rows during a batch failure
will report fewer vectors than expected, and missing vectors can't be found no
matter how well-tuned the search is (indistinguishable from a recall bug unless you
check counts). Third, verify the embedding model used to generate vectors for the
reindex is the *same* model/version as the one generating query embeddings — a
silent model upgrade on one side but not the other means you're comparing vectors
from two different embedding spaces, which tanks similarity scores across the board,
not just edge cases. Only after ruling out these three (parameters, completeness,
embedding-model consistency) would you suspect a genuine ANN algorithm or
data-distribution issue.

### D4. Derive how many candidates you need to overfetch to guarantee ~k results after a filter with a given selectivity.

**Answer:** If a metadata filter matches a fraction `s` (selectivity) of the corpus,
and filtering happens *after* the ANN search returns its top `n` candidates, the
expected number of survivors is `n × s` (treating filter membership as roughly
independent of vector-similarity rank — a reasonable approximation unless the
filtered attribute correlates strongly with the embedding, e.g. clearance items
clustering together, as in War Story #4 above). To guarantee an expected `k`
survivors: `n × s ≥ k` → `n ≥ k / s`. Example: `k=20`, `s=0.02` (2% selectivity) →
`n ≥ 20/0.02 = 1,000` candidates must be fetched pre-filter. Because this is an
*expectation*, not a guarantee (the actual count behaves like a hypergeometric/
binomial draw with variance `n·s·(1-s)`), production systems add a safety
multiplier — commonly 1.5-3x the computed minimum — so the realistic answer for
`k=20, s=0.02` is closer to `n ≈ 1,500-3,000`, with the exact multiplier tuned
against how tail-sensitive the product is to "fewer than k results shown."

### D5. Derive the IVF `fraction_scanned` formula and apply it to N=1,000,000 vectors, k=1,000 clusters, nprobe=50.

**Answer:** IVF's k-means step partitions N vectors into k clusters, so each holds
`N/k` vectors on average. Searching `nprobe` of the `k` clusters at query time means
comparing against a `nprobe/k` fraction of all clusters, and — assuming clusters are
roughly balanced — a `nprobe/k` fraction of all vectors too: `fraction_scanned ≈
nprobe/k`. Plugging in: `fraction_scanned = 50/1,000 = 0.05` = 5% of the dataset,
i.e. ≈ 50,000 vectors compared instead of all 1,000,000 — a 20x reduction in
comparisons versus brute force (1/0.05 = 20), which directly translates to roughly
20x lower query latency (modulo fixed index overhead like centroid lookup). The
recall cost of only scanning 5% is that any true nearest neighbor sitting in one of
the 950 unsearched clusters is missed entirely — which is why `nprobe` is tuned
upward whenever recall benchmarks come back too low, at the direct, linear cost of
scanning more of the dataset.

### D6. Derive Product Quantization's memory savings and explain when the recall loss is worth it.

**Answer:** PQ replaces a `d`-dimensional float32 vector (`4d` bytes) with `m`
sub-quantizer codes of 1 byte each (`m` bytes, since 256 = 2⁸ centroids per
sub-quantizer fits in a byte), giving a compression ratio of `4d/m`. For d=768,
m=96: `4×768/96 = 32x` compression — a 10M-vector index shrinks from ~30.7GB
(float32) to ~0.96GB (PQ codes). The recall cost comes from lossy quantization: each
`d/m`-dimensional sub-vector is snapped to the nearest of only 256 pre-trained
centroids, so the reconstructed vector is an approximation, not the original —
distances computed on PQ codes are approximate distances, which is why PQ is nearly
always paired with a re-ranking step (fetch more candidates than needed via the fast
approximate PQ distance, then re-score the top candidates using their exact float32
vectors, kept in a smaller "hot" store or fetched on demand). PQ is worth the recall
tradeoff exactly when the index no longer fits in RAM at full precision — once
you're choosing between "32x smaller but slightly lossy" and "the exact index
doesn't fit on the machine you can afford," PQ (or its close relative, IVF+PQ, used
by FAISS at billion-vector scale) is the standard answer.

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
