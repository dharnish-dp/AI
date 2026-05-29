# Lesson 31 — Model Serving: FastAPI, TorchServe, and Production APIs

## Goal
Deploy ML models as production APIs. A model that isn't deployed helps no one.
Learn to serve models efficiently, handle load, and deploy with Docker.

## Prerequisites
Lessons 10, 14-16, Docker knowledge (your existing Docker course)

## After This Lesson You Will Be Able To
- Wrap any ML model in a FastAPI service
- Optimize inference for throughput and latency
- Build the complete Docker container for your model service
- Handle concurrent requests and graceful degradation

---

## The Model Serving Stack

```
CLIENT REQUEST
      ↓
LOAD BALANCER (nginx / cloud LB)
      ↓
MODEL API SERVER (FastAPI)
  - Input validation
  - Preprocessing
  - Model inference
  - Postprocessing
      ↓
MONITORING (log predictions, latency, errors)
```

---

## Option 1: FastAPI — Universal Model Serving

FastAPI works for ANY model type: sklearn, PyTorch, XGBoost, LLM wrappers, anything.

```python
# app.py
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, validator
from typing import List, Optional
import numpy as np
import pickle
import time
import logging

# --- MODEL LOADING (once at startup) ---
import mlflow
import mlflow.pyfunc

app = FastAPI(title="House Price Predictor", version="1.0.0")
logger = logging.getLogger("uvicorn")

# Global model — loaded once, reused for all requests
model = None
preprocessor = None

@app.on_event("startup")
async def load_model():
    global model, preprocessor
    model = mlflow.pyfunc.load_model("models:/house-predictor/Production")
    with open("preprocessing_pipeline.pkl", "rb") as f:
        preprocessor = pickle.load(f)
    logger.info("Model loaded successfully")


# --- REQUEST/RESPONSE SCHEMAS ---
class PredictionRequest(BaseModel):
    sqft:     float
    bedrooms: int
    bathrooms: float
    location: str
    year_built: int

    @validator('sqft')
    def sqft_must_be_positive(cls, v):
        if v <= 0:
            raise ValueError('sqft must be positive')
        return v

    @validator('bedrooms')
    def bedrooms_valid(cls, v):
        if not 1 <= v <= 20:
            raise ValueError('bedrooms must be 1-20')
        return v

class PredictionResponse(BaseModel):
    predicted_price: float
    confidence_interval: Optional[List[float]]
    model_version: str
    latency_ms: float


# --- ENDPOINTS ---
@app.get("/health")
async def health_check():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "healthy", "model": "loaded"}

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    start = time.time()

    try:
        # Convert to DataFrame for preprocessing
        import pandas as pd
        input_df = pd.DataFrame([request.dict()])

        # Preprocess
        processed = preprocessor.transform(input_df)

        # Predict
        prediction = model.predict(processed)[0]

        latency_ms = (time.time() - start) * 1000
        logger.info(f"Prediction: {prediction:.0f}, Latency: {latency_ms:.1f}ms")

        return PredictionResponse(
            predicted_price=round(float(prediction), 2),
            confidence_interval=None,
            model_version="1.0.0",
            latency_ms=round(latency_ms, 2)
        )

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict/batch", response_model=List[PredictionResponse])
async def predict_batch(requests: List[PredictionRequest]):
    """Batch endpoint — more efficient than N single calls."""
    import pandas as pd
    start = time.time()
    input_df = pd.DataFrame([r.dict() for r in requests])
    processed = preprocessor.transform(input_df)
    predictions = model.predict(processed)
    latency_ms  = (time.time() - start) * 1000

    return [
        PredictionResponse(
            predicted_price=round(float(p), 2),
            confidence_interval=None,
            model_version="1.0.0",
            latency_ms=round(latency_ms / len(requests), 2)
        )
        for p in predictions
    ]
```

### Running It

```bash
# Development
uvicorn app:app --reload --port 8000

# Production
uvicorn app:app --workers 4 --port 8000

# Test
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sqft": 1500, "bedrooms": 3, "bathrooms": 2, "location": "NYC", "year_built": 2010}'
```

---

## Containerizing the Model Service

```dockerfile
# Dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (cached if requirements.txt doesn't change)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy app and model artifacts
COPY app.py .
COPY preprocessing_pipeline.pkl .

# Environment
ENV MODEL_URI=models:/house-predictor/Production
ENV MLFLOW_TRACKING_URI=http://mlflow:5000
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
```

```yaml
# docker-compose.yml
version: '3.8'
services:
  model-api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - MLFLOW_TRACKING_URI=http://mlflow:5000
    depends_on:
      - mlflow
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 5s
      retries: 3

  mlflow:
    image: ghcr.io/mlflow/mlflow
    ports:
      - "5000:5000"
    volumes:
      - mlflow-data:/mlflow

volumes:
  mlflow-data:
```

---

## Deep Learning Model Serving — TorchServe

For PyTorch models at scale, TorchServe provides model management, batching, and GPU support.

```python
# create_handler.py — custom handler for your PyTorch model
import torch
import json
from ts.torch_handler.base_handler import BaseHandler

class SentimentHandler(BaseHandler):
    def initialize(self, context):
        """Load model and tokenizer."""
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        self.model = AutoModelForSequenceClassification.from_pretrained(
            context.model_dir
        )
        self.model.eval()

    def preprocess(self, data):
        """Tokenize input text."""
        texts = [item['body'].decode('utf-8') for item in data]
        return self.tokenizer(texts, padding=True, truncation=True, return_tensors="pt")

    def inference(self, inputs):
        with torch.no_grad():
            outputs = self.model(**inputs)
        return outputs.logits

    def postprocess(self, logits):
        probs = torch.softmax(logits, dim=-1)
        return [{"positive": float(p[1]), "negative": float(p[0])} for p in probs]
```

```bash
# Package model for TorchServe
torch-model-archiver \
  --model-name sentiment \
  --version 1.0 \
  --model-file bert_model/ \
  --handler create_handler.py:SentimentHandler \
  --export-path ./model-store

# Start TorchServe
torchserve --start --model-store ./model-store --models sentiment.mar

# Inference
curl -X POST http://localhost:8080/predictions/sentiment \
  -T input.txt
```

---

## Optimizing Inference Performance

### Batching

```python
# Process multiple requests together (GPU utilization++)
from fastapi import BackgroundTasks
import asyncio
from collections import deque

class BatchProcessor:
    def __init__(self, model, max_batch=32, max_wait=0.05):
        self.model = model
        self.max_batch = max_batch
        self.max_wait  = max_wait  # seconds
        self.queue = deque()
        self.processing = False

    async def predict(self, features):
        future = asyncio.get_event_loop().create_future()
        self.queue.append((features, future))
        if not self.processing:
            asyncio.create_task(self._process_batch())
        return await future

    async def _process_batch(self):
        self.processing = True
        await asyncio.sleep(self.max_wait)   # wait to accumulate batch

        batch_items = []
        while self.queue and len(batch_items) < self.max_batch:
            batch_items.append(self.queue.popleft())

        features  = np.array([item[0] for item in batch_items])
        futures   = [item[1] for item in batch_items]

        predictions = self.model.predict(features)   # one GPU call for whole batch

        for future, pred in zip(futures, predictions):
            future.set_result(pred)

        self.processing = False
        if self.queue:
            asyncio.create_task(self._process_batch())
```

### Model Quantization (PyTorch)

```python
# INT8 quantization: 4× memory reduction, ~3× speedup on CPU
model_quantized = torch.quantization.quantize_dynamic(
    model,
    {nn.Linear},        # quantize linear layers
    dtype=torch.qint8
)

# Inference is 2-3× faster on CPU-bound servers
# ONNX export: even more portable and fast
import torch.onnx
torch.onnx.export(model, sample_input, "model.onnx")
# Use onnxruntime for inference — typically 2-4× faster than PyTorch on CPU
```

---

## Summary

- FastAPI: wrap any model in a production-ready API with validation, health checks, batching
- Docker + docker-compose: same containerization skills you already have from Docker course
- TorchServe: production serving for PyTorch models with model management and GPU batching
- Batching: process multiple requests together → GPU utilization → higher throughput
- Quantization: int8 models are 4× smaller and 2-3× faster on CPU
- Always add a /health endpoint — load balancers need it for zero-downtime deployment

---

## Check Your Understanding — Q&A

### Q1. Your model API has a p99 latency of 800ms. Users expect <200ms. What do you investigate?

**Answer:** Profile the full request path: (1) Preprocessing time (log separately). (2) Model
inference time (the actual prediction). (3) Network/serialization overhead. For sklearn/XGBoost:
preprocessing is usually the bottleneck — optimize with vectorized Pandas or NumPy.
For PyTorch: check if running on CPU (use GPU, or use quantization). For all: implement
batching (process multiple concurrent requests together). Check if model is being reloaded
per request (load once at startup). p99 vs median: if p50=50ms but p99=800ms, there's
occasional slowness — check for garbage collection, cold starts, or outlier inputs.

---

### Q2. How do you deploy a model update without downtime?

**Answer:** Rolling deployment: (1) Build new Docker image with updated model. (2) Deploy new
container alongside old one. Load balancer routes to both. (3) Gradually shift traffic: 10%
new, 90% old → monitor metrics → 50/50 → 100% new. (4) Keep old container running for
quick rollback if metrics degrade. With Kubernetes: use Deployment rolling update strategy.
With docker-compose: use docker-compose up --scale model-api=2, then remove old container.
Never replace all instances at once — always maintain capacity during the swap.

---

### Q3. Your model API works with single requests but crashes under load (100 concurrent users). What's wrong?

**Answer:** Likely a thread-safety issue: (1) Sklearn/XGBoost predictions are thread-safe,
but preprocessing that modifies shared state isn't. Check for global mutable variables.
(2) PyTorch with CUDA: `torch.no_grad()` context is thread-safe, but model.to('cuda') calls
must happen before serving. (3) Memory: 100 concurrent large batches may exhaust RAM/VRAM —
implement request queuing or rate limiting. Fix: use `uvicorn --workers 4` (multiple
processes, no shared state), implement a request queue, add connection limits at nginx level.

---

### Q4. Why should the model be loaded at startup (`@app.on_event("startup")`) rather than inside the prediction endpoint?

**Answer:** Loading a model (deserializing weights, loading ONNX graph) takes 1-60 seconds
depending on model size. If loaded per request: first request to each worker takes 60s,
users timeout, retries cause more loads, cascade failure. Loaded once at startup: the
60-second cost happens once when the server starts (not affecting users), all subsequent
requests reuse the already-loaded model in-memory. The model is thread-safe to call from
multiple concurrent requests once loaded. Also: startup failures fail-fast (you know
immediately if model can't load), rather than discovering it on first production request.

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
