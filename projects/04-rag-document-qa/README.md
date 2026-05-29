# Project 04 — RAG Document Q&A System

## What You Build
A production RAG system that answers questions about any document collection.
Users upload PDFs/text, ask questions in natural language, get cited answers.

## Skills Applied
Lessons 21 (embeddings), 22 (prompting), 23 (RAG), 27 (vector databases), 25 (APIs)

## The Task
Build a document Q&A system with:
- PDF/text ingestion and chunking
- Semantic search over documents
- LLM-generated answers with source citations
- Web interface

## What You Build Step by Step

### Step 1: Document Ingestion Pipeline
- PDF parsing (pypdf library)
- Smart chunking: split on paragraphs/sentences, 400 words with 50-word overlap
- Embed each chunk (all-MiniLM-L6-v2)
- Store in ChromaDB with metadata (filename, page, chunk_id)

### Step 2: Retrieval
- Semantic search (top-5 most relevant chunks)
- Hybrid retrieval: BM25 + semantic (RRF fusion)
- Deduplication: remove near-duplicate chunks

### Step 3: Generation
- Build grounded prompt with retrieved chunks
- Claude API with temperature=0
- Parse response for citations
- Fall back to "I don't know" when not in documents

### Step 4: FastAPI Backend
- POST /documents/upload — ingest new documents
- POST /query — answer questions
- GET /documents — list ingested documents
- DELETE /documents/{id} — remove document

### Step 5: Simple Web UI
- HTML/JS frontend (or use Streamlit)
- Upload documents, ask questions, see sources
- Chat history within session

## Expected Results
- Answers grounded in documents: >95% of answers cite real content
- Retrieval latency: <100ms
- E2E response: <3s (including LLM generation)

## Setup

```bash
pip install anthropic chromadb sentence-transformers pypdf fastapi uvicorn
pip install rank_bm25  # for hybrid search
```

## Files to Create
- `ingest.py` — document loading, chunking, embedding, indexing
- `retrieval.py` — hybrid search + reranking
- `rag.py` — full RAG pipeline (retrieve + generate)
- `app.py` — FastAPI backend
- `frontend/index.html` — simple web UI
- `docker-compose.yml`
