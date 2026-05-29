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

## Summary

- Embeddings: dense vectors where geometric distance = semantic similarity
- Word2Vec: static word embeddings trained on context prediction
- BERT: contextual embeddings — same word gets different vectors in different contexts
- Sentence embeddings: one vector per sentence, best for semantic search
- Cosine similarity: the standard metric for comparing embeddings
- Build semantic search: embed corpus once, embed query at search time, return top-k by cosine similarity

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
