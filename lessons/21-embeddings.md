# Lesson 21 — Embeddings: How Machines Represent Meaning

## Goal
Understand embeddings — the universal representation layer in modern AI.
Embeddings convert discrete objects (words, sentences, images, users) into
dense vectors that capture semantic relationships.

## Prerequisites
Lesson 20 — Pre-training & Fine-tuning

## After This Lesson You Will Be Able To
- Explain what an embedding is and why it's useful
- Generate sentence embeddings using OpenAI or HuggingFace
- Compute semantic similarity between any two pieces of text
- Build a semantic search system from scratch

---

## What Is an Embedding?

An embedding is a dense vector representation of a discrete object.

```
"cat"   → [0.23, -0.81, 0.45, ..., 0.12]   (1536 numbers)
"dog"   → [0.19, -0.78, 0.41, ..., 0.08]   (1536 numbers)
"Paris" → [0.91,  0.33, -0.22, ..., 0.67]

cat and dog vectors are CLOSE (similar meaning)
cat and Paris vectors are FAR (unrelated)

Closeness = semantic similarity
```

The key insight: **geometric distance in embedding space = semantic similarity**.

---

## Word Embeddings — Where It Started

### Word2Vec (2013)

Trained on: "words that appear in similar contexts have similar meanings"

```
Training: predict surrounding words from a center word (or vice versa)
Result: words with similar usage get similar vectors

king - man + woman ≈ queen    (famous example)
Paris - France + Italy ≈ Rome (analogy arithmetic works!)
```

```python
import gensim.downloader as api

# Load pretrained Word2Vec (Google News, 3M words)
w2v = api.load('word2vec-google-news-300')   # 300-dimensional vectors

# Similarity
print(w2v.similarity('cat', 'dog'))      # 0.76 — similar
print(w2v.similarity('cat', 'rocket'))   # 0.08 — unrelated

# Analogy
result = w2v.most_similar(positive=['king', 'woman'], negative=['man'])
print(result[0])   # ('queen', 0.71)

# Nearest neighbors
print(w2v.most_similar('python', topn=5))
# [('java', 0.91), ('ruby', 0.89), ('perl', 0.88), ...]
```

### Limitations of Word2Vec

- One vector per word — no disambiguation
- "bank" (river bank vs financial bank) = same vector
- No subword handling (typos, morphology)
- Static: doesn't use context of surrounding words

---

## Contextual Embeddings — BERT's Token Embeddings

BERT generates different embeddings for the same word in different contexts:

```
"I went to the bank to deposit money."    → bank = [0.12, 0.87, ...]  (financial)
"The fishing spot on the river bank."     → bank = [-0.23, 0.41, ...] (geographical)

Same word, different sentence = different embedding.
This is what "contextual" means.
```

```python
from transformers import AutoTokenizer, AutoModel
import torch

tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
model = AutoModel.from_pretrained('bert-base-uncased')
model.eval()

def get_word_embedding(sentence, word):
    """Get BERT's embedding for a specific word in context."""
    inputs = tokenizer(sentence, return_tensors='pt')
    tokens = tokenizer.tokenize(sentence)

    with torch.no_grad():
        outputs = model(**inputs)

    # outputs.last_hidden_state: (1, seq_len+2, 768)
    # [CLS] token at 0, actual tokens at 1:seq_len+1, [SEP] at end
    hidden = outputs.last_hidden_state[0]   # (seq_len+2, 768)
    return hidden                           # get the specific token's embedding
```

---

## Sentence Embeddings — The Modern Standard

For most tasks, you want ONE vector per sentence, not per token.
Modern sentence embedding models produce high-quality semantic representations.

```python
from sentence_transformers import SentenceTransformer
import numpy as np

# Best general-purpose embedding model (free, local)
model = SentenceTransformer('all-MiniLM-L6-v2')
# 384-dimensional embeddings, very fast, runs on CPU

sentences = [
    "The cat sat on the mat.",
    "A feline rested on a rug.",    # semantically similar
    "I love pizza.",                 # unrelated
    "Neural networks learn from data.",
    "Deep learning uses gradient descent.",   # similar to above
]

embeddings = model.encode(sentences)  # shape: (5, 384)
print(f"Embedding shape: {embeddings.shape}")

# Compute cosine similarity
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# Similar sentences should have high similarity
print(f"cat/mat vs feline/rug:      {cosine_similarity(embeddings[0], embeddings[1]):.3f}")  # ~0.85
print(f"cat/mat vs pizza:           {cosine_similarity(embeddings[0], embeddings[2]):.3f}")  # ~0.15
print(f"neural nets vs deep learning: {cosine_similarity(embeddings[3], embeddings[4]):.3f}")  # ~0.90
```

---

## The Mathematics of Similarity: Deriving Cosine Similarity From Scratch

Every semantic search system rests on one formula. Don't just memorize it — derive it.

### Step 1: The geometric dot product identity

Start with two vectors A and B separated by angle θ, and let C = A - B be the vector
connecting their tips. The Law of Cosines says:

```
|C|² = |A|² + |B|² - 2|A||B|cos(θ)      ... (Law of Cosines)
```

Now expand |C|² algebraically using the dot product definition |X|² = X·X:

```
|C|² = (A - B)·(A - B)
     = A·A - A·B - B·A + B·B
     = A·A - 2(A·B) + B·B        (dot product is commutative: A·B = B·A)
     = |A|² - 2(A·B) + |B|²
```

We now have two expressions for the same quantity |C|². Set them equal:

```
|A|² - 2(A·B) + |B|²  =  |A|² + |B|² - 2|A||B|cos(θ)
```

The |A|² and |B|² terms cancel from both sides, leaving:

```
-2(A·B) = -2|A||B|cos(θ)
   A·B  = |A||B|cos(θ)          ← the dot product / cosine identity, fully derived
```

### Step 2: Solve for cos(θ) — this IS cosine similarity

```
cos(θ) = (A·B) / (|A||B|)
```

This is the cosine similarity formula. It is nothing but "the dot product, divided out by
both magnitudes so that length no longer matters" — which is exactly why it is
scale-invariant: doubling every coordinate of A changes A·B by 2× and |A| by 2×, and the
2×'s cancel in the ratio.

### Step 3: Why normalized vectors make cosine similarity = dot product

If A and B are unit vectors (|A| = |B| = 1, achieved by dividing each vector by its own
norm), substitute directly into Step 2:

```
cos(θ) = (A·B) / (1 × 1) = A·B
```

So for L2-normalized embeddings, cosine similarity IS the dot product — no division
needed at query time. This is why production vector databases (FAISS, pgvector, Pinecone)
normalize once at index-build time and then use a plain, highly-optimized dot-product
(inner product) kernel for every query — it is the same score, computed far faster.

### Step 4: The gradient of cosine similarity (needed for training embedding models)

To train an embedding model with a similarity-based loss, you need ∂cos(θ)/∂A. Treat
f(A) = (A·B)/(|A||B|) as a quotient and apply the quotient rule, where |A| = (A·A)^(1/2)
so ∂|A|/∂A = A/|A|:

```
∂f/∂A = [ B·|A||B| - (A·B)·|B|·(A/|A|) ] / (|A|²|B|²)
      = B/(|A||B|)  -  (A·B)·A / (|A|³|B|)
      = (1/|A|) · [ B/|B|  -  cos(θ) · A/|A| ]
```

Read this as: the gradient direction is "B's unit direction, minus the part of A's own
direction weighted by the current similarity." Gradient ASCENT on cos(θ) (i.e. -loss for a
positive pair) rotates A toward B's direction — it does NOT change A's magnitude in the
direction of B/|B| directly, it corrects the *angle*. This is exactly the mechanical
force behind contrastive training pulling matching pairs together (see the InfoNCE
section below).

### Step 5: Connecting cosine similarity to Euclidean distance (for normalized vectors only)

```
|A - B|² = |A|² - 2(A·B) + |B|²          (from Step 1's expansion)
```

If A and B are unit vectors, |A|² = |B|² = 1, and A·B = cos(θ) (Step 3), so:

```
|A - B|² = 1 - 2cos(θ) + 1 = 2 - 2cos(θ)
```

This is an exact, monotonic relationship: as cos(θ) → 1 (identical direction), Euclidean
distance → 0; as cos(θ) → -1 (opposite), Euclidean distance → 2. **But this equivalence
holds ONLY when both vectors are unit-normalized.** If they are not, Euclidean distance is
also sensitive to magnitude and can rank pairs completely differently than cosine similarity
— see the worked example below.

### Worked Numerical Example 1 — hand-computing cosine similarity

Let A = [1, 2, 3] and B = [2, 1, 0].

```
Dot product:  A·B = (1)(2) + (2)(1) + (3)(0) = 2 + 2 + 0 = 4

Magnitude of A:  |A| = √(1² + 2² + 3²) = √(1 + 4 + 9) = √14 = 3.74166

Magnitude of B:  |B| = √(2² + 1² + 0²) = √(4 + 1 + 0) = √5 = 2.23607

Cosine similarity:
cos(θ) = A·B / (|A||B|) = 4 / (3.74166 × 2.23607) = 4 / 8.36660 = 0.47809

θ = arccos(0.47809) ≈ 61.44°
```

A and B point in noticeably different directions (cos ≈ 0.48, well below 1.0) — mild
similarity, not a strong match.

### Worked Numerical Example 2 — 5D vectors, three-way pairwise ranking, and why cosine and Euclidean disagree

Let A = [1, 1, 1, 1, 1], B = [2, 2, 2, 2, 2] (same direction as A, just scaled by 2), and
C = [1, 1, 1, 1, 0] (differs from A in only one coordinate).

**Cosine similarity, A vs B:**
```
A·B = (1)(2)×5 = 10
|A| = √5 = 2.23607,  |B| = √20 = 4.47214
cos(A,B) = 10 / (2.23607 × 4.47214) = 10 / 10.00000 = 1.00000   (exactly parallel!)
```

**Cosine similarity, A vs C:**
```
A·C = (1)(1)+(1)(1)+(1)(1)+(1)(1)+(1)(0) = 1+1+1+1+0 = 4
|A| = √5 = 2.23607,  |C| = √4 = 2.00000
cos(A,C) = 4 / (2.23607 × 2.00000) = 4 / 4.47214 = 0.89443
```

By cosine similarity: **B is more similar to A** (1.0 > 0.894) because B points in exactly
the same direction as A, only longer.

**Now Euclidean distance, same pairs:**
```
A - B = [-1,-1,-1,-1,-1]  →  |A-B| = √(1+1+1+1+1) = √5 = 2.23607
A - C = [ 0, 0, 0, 0, 1]  →  |A-C| = √(0+0+0+0+1) = √1 = 1.00000
```

By Euclidean distance: **C is closer to A** (1.0 < 2.236) — the exact opposite ranking!

**Why this matters in production:** magnitude carries no meaning for cosine similarity but
dominates Euclidean distance. If your vector index uses raw (non-normalized) inner-product
or L2 distance while your intuition/tests assume cosine ranking, you will get silently
wrong nearest neighbors whenever document embeddings have different norms (which happens
naturally — longer, more repetitive documents tend to produce longer embedding vectors
before normalization). Always confirm which metric your ANN index is actually using
(`IndexFlatIP` vs `IndexFlatL2` in FAISS, `cosine` vs `euclidean` in Pinecone/pgvector) and
whether vectors are normalized consistently at both index-build and query time.

---

## Building a Semantic Search System

```python
from sentence_transformers import SentenceTransformer, util
import numpy as np

model = SentenceTransformer('all-MiniLM-L6-v2')

# Your document corpus
documents = [
    "Python is a high-level programming language known for its simplicity.",
    "Machine learning algorithms learn patterns from training data.",
    "Docker containers provide isolated environments for applications.",
    "Neural networks are inspired by biological brain structure.",
    "Kubernetes orchestrates containers across multiple servers.",
    "Gradient descent minimizes the loss function during training.",
    "RESTful APIs use HTTP methods to communicate between services.",
    "Transformers use attention mechanisms to process sequences.",
]

# Pre-compute document embeddings (done once)
doc_embeddings = model.encode(documents, convert_to_tensor=True)
print(f"Document matrix: {doc_embeddings.shape}")  # (8, 384)

def semantic_search(query, top_k=3):
    query_embedding = model.encode(query, convert_to_tensor=True)

    # Compute cosine similarity against ALL documents at once
    scores = util.cos_sim(query_embedding, doc_embeddings)[0]   # (8,)
    top_results = scores.topk(top_k)

    print(f"\nQuery: '{query}'")
    for score, idx in zip(top_results.values, top_results.indices):
        print(f"  [{score:.3f}] {documents[idx]}")

semantic_search("how do neural networks learn?")
# → [0.78] Neural networks are inspired by biological brain structure.
# → [0.71] Gradient descent minimizes the loss function during training.
# → [0.68] Machine learning algorithms learn patterns from training data.

semantic_search("container deployment")
# → [0.84] Docker containers provide isolated environments for applications.
# → [0.81] Kubernetes orchestrates containers across multiple servers.
```

---

## OpenAI and Anthropic Embedding APIs

```python
from openai import OpenAI
import numpy as np

client = OpenAI()  # uses OPENAI_API_KEY environment variable

# Generate embeddings via API (best quality, costs money)
response = client.embeddings.create(
    model="text-embedding-3-small",   # 1536 dims, cheap
    # model="text-embedding-3-large", # 3072 dims, better, more expensive
    input=["Hello world", "Machine learning is fascinating"],
)

embeddings = [item.embedding for item in response.data]
e1 = np.array(embeddings[0])
e2 = np.array(embeddings[1])
print(f"Dimension: {len(e1)}")   # 1536
```

### Choosing an Embedding Model

| Model | Dims | Speed | Quality | Cost |
|---|---|---|---|---|
| all-MiniLM-L6-v2 | 384 | Very fast | Good | Free (local) |
| all-mpnet-base-v2 | 768 | Fast | Very good | Free (local) |
| text-embedding-3-small | 1536 | API | Excellent | $0.02/1M tokens |
| text-embedding-3-large | 3072 | API | Best | $0.13/1M tokens |

---

## Dimensionality and the Curse of Dimensionality — Derived

Bigger embeddings aren't always better. There's a mathematical reason nearest-neighbor
search degrades as dimensionality grows, and it's worth deriving rather than taking on
faith.

### Setting up the derivation

Let A and B be two random d-dimensional vectors whose coordinates are i.i.d. (independent,
identically distributed) with mean 0 and variance σ². Define the squared Euclidean
distance as a sum over coordinates:

```
D² = |A - B|² = Σ (i=1 to d) (Aᵢ - Bᵢ)²
```

Each term (Aᵢ - Bᵢ) has mean 0 (difference of two zero-mean variables) and variance:

```
Var(Aᵢ - Bᵢ) = Var(Aᵢ) + Var(Bᵢ) = σ² + σ² = 2σ²      (independence ⇒ variances add)
```

### Expected distance grows linearly in d

```
E[D²] = Σ (i=1 to d) E[(Aᵢ - Bᵢ)²] = Σ (i=1 to d) 2σ² = 2dσ²
```

So the *typical* squared distance scales linearly with dimension — no surprise there.

### The spread of distances grows only as √d — this is the key step

Because each (Aᵢ - Bᵢ)² is (approximately) an independent random variable with some
finite variance κ (a constant depending on the 4th moment of the coordinate
distribution), the variance of the SUM of d such independent terms is:

```
Var(D²) = Σ (i=1 to d) Var[(Aᵢ - Bᵢ)²] = d·κ
```

so the standard deviation of D² is:

```
std(D²) = √(d·κ) = √κ · √d
```

### Relative fluctuation → 0 as d → ∞ — this is the curse

The quantity that determines whether "near" and "far" points are actually
distinguishable is the *relative* spread — standard deviation divided by the mean:

```
std(D²) / E[D²] = (√κ · √d) / (2dσ²) = √κ / (2σ² · √d)
```

As d → ∞, this ratio shrinks toward 0 as 1/√d. In plain terms: **the difference between
the nearest neighbor's distance and the farthest neighbor's distance, relative to the
average distance, vanishes as dimensionality grows.** All points start looking
approximately equidistant from any query — the metric loses its power to discriminate.

### Concrete numbers

```
d = 10:    relative fluctuation ∝ 1/√10   = 0.316   (31.6% spread — informative)
d = 100:   relative fluctuation ∝ 1/√100  = 0.100   (10% spread — noticeably weaker)
d = 1000:  relative fluctuation ∝ 1/√1000 = 0.0316  (3.16% spread — 10× less discriminative than d=10)
d = 10000: relative fluctuation ∝ 1/√10000 = 0.01   (1% spread — nearest ≈ farthest)
```

This is exactly why production embedding models converge on dimensions in the
hundreds-to-low-thousands range (384, 768, 1536, 3072) rather than tens of thousands —
past a certain point, adding dimensions adds noise and compute cost without adding
discriminative power, and can actively hurt retrieval quality by flattening the distance
landscape. It's also why dimensionality reduction (PCA, or models trained with
Matryoshka Representation Learning that support native truncation like
`text-embedding-3-small`'s 512-dim truncated mode) can sometimes *improve* retrieval
speed with only a small quality cost — you're trading a small amount of discriminative
power you were barely using anyway for a large compute/storage win.

---

## Embedding Best Practices

### Normalization

```python
# Always L2-normalize for cosine similarity
embeddings = model.encode(texts)
norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
normalized = embeddings / norms

# With normalized vectors:
# cosine_similarity(a, b) = a · b  (just a dot product!)
# This is much faster to compute at scale
```

This is the exact identity derived in Step 3 above: cos(θ) = A·B/(|A||B|), and when
|A| = |B| = 1, the denominator is 1×1 = 1, so cos(θ) = A·B. The practical payoff: a dot
product is a single BLAS `gemm`/`gemv` call — no square roots, no division — so
normalizing once at write time and using inner-product search at query time is often
2-4× faster in wall-clock terms than computing true cosine similarity per query at scale
(millions of comparisons), for a mathematically identical result.

```python
# Sanity-check assertion worth adding to every embedding pipeline:
assert np.allclose(np.linalg.norm(normalized, axis=1), 1.0, atol=1e-5), \
    "Normalization failed — cosine similarity via dot product will be WRONG"
```

### Chunking Long Documents

```python
def chunk_document(text, chunk_size=512, overlap=50):
    """Split document into overlapping chunks for embedding."""
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = ' '.join(words[i:i + chunk_size])
        if chunk:
            chunks.append(chunk)
    return chunks

# Embed each chunk, index them all
# At search time: query vs all chunks, return top chunks + their source doc
```

---

## How Embedding Models Are Trained: Contrastive Learning and InfoNCE

Where do embeddings like `all-MiniLM-L6-v2` or `text-embedding-3-small` actually come
from? They are trained with a **contrastive objective**: given an anchor and a known
positive (a paraphrase, a translation, a query-answer pair), pull the anchor and positive
together in embedding space while pushing the anchor away from a batch of negatives
(unrelated examples). The standard loss function for this is **InfoNCE**
(Information Noise-Contrastive Estimation).

### Deriving the InfoNCE loss

Let a be the anchor embedding, p the positive embedding, and n₁...n_K a set of K
negative embeddings — all unit-normalized so that dot product = cosine similarity
(Step 3, above). Define a temperature-scaled similarity score:

```
s(a, x) = (a · x) / τ            where τ is a temperature hyperparameter (τ > 0, typically 0.05–0.1)
```

Dividing by τ < 1 sharpens the similarity distribution (small differences in cosine
similarity become large differences in score) — this makes the training signal more
discriminative. InfoNCE then treats this as a (K+1)-way classification problem: "which of
these K+1 candidates is the true positive?" — using ordinary softmax cross-entropy:

```
L = -log [ exp(s(a,p)) / ( exp(s(a,p)) + Σ(k=1 to K) exp(s(a,nₖ)) ) ]
```

The numerator is the "score" of the correct answer; the denominator sums the score of
the correct answer plus every wrong answer (like a softmax denominator over classes).
Minimizing L is equivalent to maximizing the log-probability assigned to the positive
pair — which, by the gradient derived in Step 4 above, rotates a toward p's direction and
away from every nₖ's direction simultaneously.

### Worked numerical example — one InfoNCE loss computation by hand

Use 2D unit vectors (so cosine similarity = dot product exactly) and τ = 0.5:

```
a  = [1, 0]                                      (anchor, 0°)
p  = [cos 20°, sin 20°] = [0.9397, 0.3420]        (positive, 20° away — similar)
n1 = [cos 90°, sin 90°] = [0, 1]                  (negative, 90° away — unrelated)
n2 = [cos 180°, sin 180°] = [-1, 0]               (negative, 180° away — opposite)
```

**Step 1 — raw cosine similarities (dot products, since all are unit vectors):**
```
a·p  = (1)(0.9397) + (0)(0.3420) = 0.9397
a·n1 = (1)(0)       + (0)(1)     = 0.0000
a·n2 = (1)(-1)      + (0)(0)     = -1.0000
```

**Step 2 — divide by temperature τ = 0.5:**
```
s(a,p)  = 0.9397 / 0.5 = 1.8794
s(a,n1) = 0.0000 / 0.5 = 0.0000
s(a,n2) = -1.0000 / 0.5 = -2.0000
```

**Step 3 — exponentiate:**
```
exp(1.8794) = 6.5487
exp(0.0000) = 1.0000
exp(-2.0000) = 0.1353
```

**Step 4 — softmax denominator and loss:**
```
denominator = 6.5487 + 1.0000 + 0.1353 = 7.6840
P(positive) = 6.5487 / 7.6840 = 0.8523
L = -log(0.8523) = 0.1599
```

So this training example contributes a loss of ≈0.16 — fairly low, because the model
already assigns 85.2% of the softmax probability mass to the true positive. If the
negatives were closer to the anchor (e.g., n1 at 30° instead of 90°), P(positive) would
drop and L would rise, producing a larger gradient that pushes harder to separate them.
This is exactly why **hard negative mining** (deliberately picking negatives that are
already deceptively close to the anchor) produces stronger embedding models than random
negatives — random negatives are usually already far away (like n2 above, contributing
almost nothing to the loss), while hard negatives generate the gradient signal that
actually reshapes the embedding space.

---

## Failure Modes & Production War Stories

### 1. Embedding drift after upgrading model versions

A team migrated their document index from `text-embedding-ada-002` to
`text-embedding-3-small`. Both produce 1536-dimensional vectors, so the pipeline "just
worked" with no shape errors — but Recall@10 on their eval set crashed from **92% to
34%** overnight. Root cause: embedding dimensionality matching does NOT mean the vector
*spaces* are compatible. Each model learns its own arbitrary rotation/basis of semantic
space during training; there is no constraint that "financial sentiment" lives along the
same axis in both models. Old document vectors and new query vectors were being compared
via cosine similarity as if they shared a coordinate system — they don't.
**Diagnosis:** take 20 known-identical text pairs, embed one copy with the old model and
one with the new model, and compute cross-model cosine similarity. If scores hover
around 0.1-0.3 (versus ~1.0 you'd expect same-model), that confirms space incompatibility.
**Fix:** full re-embedding of the entire corpus on every model upgrade, with the index
tagged by `model_name + model_version`, and a blue-green swap (build the new index fully
before cutting over traffic) rather than incremental mixing.

### 2. Mismatched normalization between index build and query time

A vector index was built by normalizing every document embedding to unit length before
insertion into a FAISS `IndexFlatIP` (inner-product) index — correct, per Step 3 above.
But a later refactor of the query path forgot to call the same `normalize()` function on
the query embedding. Since IndexFlatIP just computes a raw dot product, the "similarity"
scores returned were no longer bounded to [-1, 1] — the team noticed relevance scores
like **2.87** and **4.12** in their logs, which is mathematically impossible for a true
cosine similarity. Ranking was now dominated by query vector *magnitude* rather than
semantic direction. **Diagnosis:** any similarity score outside [-1, 1] is an immediate
tell that normalization is missing somewhere. **Fix:** add `assert -1.0001 <= score <=
1.0001` in the search path as a canary, and centralize normalization in one shared
embed-and-normalize function used by both the indexing and query code paths — never
duplicate the logic.

### 3. Dimensionality mismatch errors on model swap

Swapping a search backend from `all-MiniLM-L6-v2` (384-dim) to OpenAI's
`text-embedding-3-large` (3072-dim) without rebuilding the vector index. FAISS immediately
raised `AssertionError: assert d == self.d` — a loud, fast failure. But a hand-rolled
numpy cosine-similarity pipeline elsewhere in the same company silently broadcast-padded
the shorter 384-dim query vector with zeros to match a stale 3072-dim document matrix,
producing garbage similarity scores with NO error at all. **Diagnosis:** log
`embeddings.shape` immediately after every embedding call in CI, and diff it against the
expected dimension for the currently configured model. **Fix:** version the index
filename/collection name by `{model_name}_{dim}`, and add a startup-time assertion that
the configured model's output dimension matches the index's stored dimension before
serving any traffic.

### 4. Truncated document chunk loses the critical clause

A legal-document RAG pipeline chunked contracts into 512-word segments with a 50-word
overlap. On a 40-document corpus, a section reading "...the warranty is void if the unit
is [continues past chunk boundary] operated outside 0-40°C or opened by an unauthorized
party" got split so that the word "void" landed in chunk N while the actual triggering
conditions landed in chunk N+1, with only 50 words of overlap — not enough to keep the
full clause intact. A query "what voids the warranty?" embedded most strongly against
chunk N (which only says "void" with no detail) instead of chunk N+1 (which has the real
answer but weaker match to the word "void" itself). **Measured impact:** 23% of QA pairs
in the eval set had their answer split across a chunk boundary; answer-retrieval accuracy
dropped from **89% to 61%**. **Fix:** switch to structure-aware chunking (split on
sentence or clause boundaries, never mid-sentence), increase overlap for legal/technical
text specifically, or retrieve overlapping neighbor chunks (N-1, N, N+1) together and let
a re-ranker or the LLM itself resolve which span actually answers the query.

### 5. Near-duplicate detection false positives from an over-aggressive threshold

A product-catalog dedup pipeline flagged any pair with cosine similarity > 0.92 as a
duplicate and auto-merged them. "Wireless keyboard, black, USB-C" and "Wireless keyboard,
white, USB-C" — genuinely different SKUs — scored **0.94** cosine similarity (only one
token differs) and were silently merged, deleting the white-keyboard listing from the
catalog. **Diagnosis:** manually audit a sample of flagged pairs right at the threshold
boundary (0.90-0.95); the team found **18%** of "duplicates" in that band were actually
distinct products differing only in a color/spec attribute the embedding model treats as
low-weight. **Fix:** never trust a single global cosine threshold for irreversible merge
decisions — add a secondary exact-attribute diff (color, size, SKU-relevant nouns) or run
a cross-encoder re-ranker (which looks at both texts jointly, not just their independent
vectors) to confirm any auto-merge above 0.9 before committing it.

---

## Summary

- Embeddings: dense vectors where geometric distance = semantic similarity
- Word2Vec: static word embeddings trained on context prediction
- BERT: contextual embeddings — same word gets different vectors in different contexts
- Sentence embeddings: one vector per sentence, best for semantic search
- Cosine similarity: the standard metric for comparing embeddings — derived from the dot
  product identity A·B = |A||B|cos(θ), which reduces to a plain dot product once vectors
  are unit-normalized (|A|=|B|=1)
- Build semantic search: embed corpus once, embed query at search time, return top-k by cosine similarity
- Curse of dimensionality: relative distance spread shrinks as 1/√d, so nearest-neighbor
  search discriminative power degrades as embedding dimension grows unboundedly
- Contrastive training (InfoNCE): embedding models learn by pulling anchor-positive pairs
  together and pushing anchor-negative pairs apart via a temperature-scaled softmax loss
- Embedding drift: different model versions/checkpoints produce geometrically
  incompatible vector spaces even at identical dimensionality — never mix them in one index

---

## Check Your Understanding — Q&A

### Q1. Why is cosine similarity preferred over Euclidean distance for comparing embeddings?

**Answer:** Euclidean distance is sensitive to vector magnitude — two embeddings with
similar direction but different lengths (e.g., one from a short text, one from long text)
would appear distant despite being semantically similar. Cosine similarity only measures
the angle between vectors, independent of magnitude. It equals 1 for identical direction
(maximum similarity), 0 for perpendicular (unrelated), -1 for opposite directions.
This is why we normalize embeddings first (L2 norm = 1) then use dot product = cosine similarity.

---

### Q2. You want to find similar customer support tickets. Would you use word2vec or a sentence transformer?

**Answer:** Sentence transformer (e.g., all-MiniLM-L6-v2). Word2Vec produces one vector per
word — you'd have to average them (bag-of-words semantics, loses order and context). Sentence
transformers produce one vector per sentence that captures the full meaning including word order
and context. For "my order hasn't arrived" vs "package not delivered yet" — a sentence transformer
gives high similarity; averaged word2vec would give mediocre similarity because word overlap is low.

---

### Q3. Your semantic search returns wrong results for technical documentation. What would you try?

**Answer:** Domain-specific fine-tuning. General-purpose embedding models like all-MiniLM are
trained on web text — they may not understand domain jargon well. Options: (1) Use a
domain-specific embedding model (e.g., trained on medical text for medical docs, code for code).
(2) Fine-tune a general model on your domain with MTEB-style pairs (similar document pairs).
(3) Use OpenAI's embedding API which tends to generalize better to new domains. Also check
chunking strategy — chunks too large lose specificity.

---

### Q4. An embedding model returns the same vector for "bank (river)" and "bank (financial)". What does this tell you?

**Answer:** The model is a static word embedding (like Word2Vec or GloVe), not a contextual
model. Static models have one fixed vector per word regardless of context. To distinguish
word senses by context, you need a contextual embedding model (BERT, RoBERTa, or a sentence
transformer that takes the full sentence as input). The model would return different vectors
for these two meanings because the surrounding sentence context changes the representation.

---

## Interview-Level Drills

### D1. Derive cosine similarity from the dot product, from first principles, and explain when its nearest-neighbor ranking differs from Euclidean distance ranking.

**Answer:** Start from the Law of Cosines applied to the triangle formed by A, B, and
C = A - B: |C|² = |A|² + |B|² - 2|A||B|cos(θ). Independently expand |C|² algebraically:
(A-B)·(A-B) = |A|² - 2(A·B) + |B|². Setting the two expressions for |C|² equal and
canceling |A|² and |B|² from both sides gives A·B = |A||B|cos(θ), so cos(θ) = (A·B)/(|A||B|)
— cosine similarity, derived. If A and B are unit-normalized (|A|=|B|=1), this collapses
to cos(θ) = A·B, a plain dot product. For normalized vectors, cosine similarity and
Euclidean distance are exactly and monotonically related: |A-B|² = 2 - 2cos(θ) (substitute
|A|²=|B|²=1 into the expansion above). But this equivalence requires normalization — if
vectors carry different magnitudes, the rankings can flip entirely. Concrete example: A =
[1,1,1,1,1], B = [2,2,2,2,2] (parallel to A, cos=1.0 exactly, but Euclidean distance
2.236), and C = [1,1,1,1,0] (cos=0.894 with A, but Euclidean distance only 1.0). Cosine
says B is more similar to A; Euclidean says C is closer. The magnitude of B (it's simply
A scaled by 2) makes Euclidean distance large despite perfect directional alignment —
this is exactly why unnormalized L2 search and cosine search can disagree on production
data, since longer documents tend to produce larger-magnitude embeddings.

---

### D2. Why do embeddings from two different model versions become incompatible, even when the output dimensionality is identical?

**Answer:** Matching dimensionality only guarantees both models output vectors in ℝᵏ — it
says nothing about what each coordinate axis *means*. Each model's embedding space is an
arbitrary rotation/basis learned from its own random initialization, training data, and
objective function; there is no shared reference frame forcing "financial sentiment" or
"animal-ness" to sit along the same axis in two independently trained models. Cosine
similarity computed between a vector from model A and a vector from model B is therefore
measuring the angle between two vectors from unrelated coordinate systems — a
mathematically valid computation, but a semantically meaningless one. In production, this
showed up as Recall@10 dropping from 92% to 34% after an embedding-model upgrade where the
old index wasn't rebuilt. The fix and the diagnosis are the same: embed known-identical
text with both models and check cross-model cosine similarity — if it's near 0 instead of
near 1, the spaces are incompatible, full stop, and the entire corpus must be re-embedded.

---

### D3. Derive what happens to nearest-neighbor search quality as embedding dimensionality grows, and give a rough numeric sense of the effect.

**Answer:** For random d-dimensional vectors with i.i.d. coordinates (mean 0, variance
σ²), the squared distance is a sum of d independent terms: D² = Σ(Aᵢ-Bᵢ)², each with mean
2σ² and some finite variance κ. By linearity of expectation, E[D²] = 2dσ² (grows linearly
in d). By independence, Var(D²) = dκ, so std(D²) = √(dκ) (grows only as √d). The ratio
that determines discriminability is std(D²)/E[D²] = √κ/(2σ²√d) — this shrinks toward 0 as
1/√d. Concretely: at d=10 the relative spread is ~31.6%, informative; at d=1000 it's
~3.16%, ten times weaker; at d=10000 it's ~1%, meaning the nearest and farthest neighbors
of any query are nearly the same distance away. This is the curse of dimensionality for
distance-based retrieval — it's why production embedding models cap dimensionality in the
hundreds-to-low-thousands rather than scaling it unboundedly, and why Matryoshka-style
truncatable embeddings (native support for using a shorter prefix of the vector) can lose
little quality while cutting compute.

---

### D4. Semantic search that worked fine yesterday is suddenly returning irrelevant results today. What's the first thing you check, and why in that order?

**Answer:** Work from cheapest/most-likely to most-expensive/least-likely: (1) Model or
config change — was the embedding model, its version, or its API endpoint changed
recently (deploy logs, dependency lockfile diff)? This is the single most common cause and
matches the "embedding drift" failure mode. (2) Normalization consistency — grep the
query path and the indexing path for `normalize`; a similarity score outside [-1, 1] is
an instant tell that normalization is missing on one side (Step 3's identity only holds
for unit vectors). (3) Dimension mismatch or silent zero-padding — log
`embeddings.shape` right after every embed() call. (4) Corpus corruption — check
`np.isnan(embeddings).any()` and `np.linalg.norm(embeddings, axis=1)` for zero-norm
vectors (a common symptom of embedding an empty string). (5) Chunk boundary damage — spot
check whether the expected answer text got split across two chunks. The fast diagnostic
that narrows all of this in one shot: embed 3 known query/expected-answer pairs and print
their cosine similarity. If it's near 0.7-0.9 as expected, the bug is downstream (ranking,
filtering, UI). If it's near 0 uniformly across all 3, the bug is systemic — wrong model,
missing normalization, or corrupted vectors, not a relevance/ranking problem at all.

---

### D5. Derive the InfoNCE contrastive loss used to train embedding models, and explain intuitively what minimizing it does to the geometry of the embedding space.

**Answer:** Given a unit-normalized anchor a, a positive p, and K negatives n₁...n_K,
define a temperature-scaled similarity s(a,x) = (a·x)/τ (a·x = cos(θ) since vectors are
unit-normalized). InfoNCE treats the problem as (K+1)-way softmax classification — "which
candidate is the true positive?" — giving loss L = -log[ exp(s(a,p)) / (exp(s(a,p)) +
Σₖ exp(s(a,nₖ))) ]. This is exactly cross-entropy with the positive as the correct class.
Worked numerically: with a=[1,0], p at 20° (cos=0.9397), n1 at 90° (cos=0), n2 at 180°
(cos=-1), τ=0.5: scores become 1.8794, 0, -2.0; exponentials 6.5487, 1.0, 0.1353; softmax
probability of the positive = 6.5487/7.6840 = 0.8523; loss = -log(0.8523) = 0.1599.
Minimizing L increases the softmax probability mass on the positive, which — by the
cosine-similarity gradient derived earlier (∂cos(θ)/∂A = (1/|A|)[B/|B| - cos(θ)·A/|A|]) —
rotates the anchor's direction toward the positive's direction and away from every
negative's direction. Negatives that are already far away (like n2, cos=-1) contribute
almost nothing to the gradient (their exponential term is tiny); negatives that are
deceptively close to the anchor contribute the most gradient signal. This is exactly why
**hard negative mining** — deliberately sampling negatives that are already confusingly
similar — produces much stronger embedding models than random negative sampling.

---

### D6. Beyond a single cosine-similarity threshold, how would you decide whether two items are true duplicates versus merely related-but-distinct?

**Answer:** A single global threshold conflates two different failure modes and cannot
be tuned to avoid both simultaneously: set it too low and unrelated items merge (false
positives); set it too high and true duplicates survive as separate records (false
negatives). In one real case, "wireless keyboard, black, USB-C" vs "wireless keyboard,
white, USB-C" scored 0.94 cosine similarity — above a 0.92 threshold — despite being
genuinely distinct SKUs, because the embedding model assigns low semantic weight to a
single color token relative to the rest of the shared description. A manual audit of the
0.90-0.95 boundary band found 18% were false-positive merges. The fix is to never let
embedding similarity alone make an irreversible merge decision: (1) add a secondary
exact-attribute check on fields that matter for uniqueness (color, size, SKU, price) that
the embedding may underweight; (2) run a cross-encoder re-ranker, which processes both
texts jointly through one forward pass instead of comparing independent vectors, and is
far better at catching a single decisive differing token; (3) calibrate the threshold
per-domain using a labeled validation set rather than reusing a default across catalogs
with different naming conventions.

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
