# Project 03 — Sentiment Analyzer (BERT Fine-tuning)

## What You Build
A production-quality sentiment analysis model fine-tuned from BERT.
Handles multi-class sentiment (positive, neutral, negative) on product reviews.

## Skills Applied
Lessons 19 (transformers), 20 (fine-tuning), 25 (APIs), 31 (serving)

## The Task
Classify product reviews as positive, neutral, or negative.
Fine-tune BERT on the Amazon Reviews or Yelp dataset.

## What You Build Step by Step

### Step 1: Dataset
- Load Amazon Product Reviews dataset (HuggingFace datasets library)
- Map 5-star ratings to 3 classes: 1-2 stars=negative, 3=neutral, 4-5=positive
- Handle class imbalance

### Step 2: Tokenization and DataLoader
- AutoTokenizer (BERT wordpiece tokenizer)
- Max length 256 tokens
- Dynamic padding per batch (more efficient)

### Step 3: Fine-tuning
- BertForSequenceClassification
- Warmup + cosine learning rate schedule
- Track per-class precision, recall, F1 in W&B

### Step 4: Error Analysis
- Which reviews does the model get wrong?
- Common mistakes: sarcasm, mixed sentiment, foreign language
- Confusion matrix

### Step 5: Production API
- FastAPI endpoint: POST /analyze with {"text": "review text"}
- Returns: {"sentiment": "positive", "confidence": 0.94, "probabilities": {...}}
- Batch endpoint for processing many reviews at once

## Expected Results
- Fine-tuned BERT-base: ~93% accuracy on held-out test set
- Inference: ~50ms per review on CPU

## Setup

```bash
pip install transformers datasets torch fastapi uvicorn
```

## Files to Create
- `preprocess.py` — tokenization and DataLoader
- `train.py` — fine-tuning with HuggingFace Trainer
- `evaluate.py` — metrics and error analysis
- `app.py` — FastAPI serving
- `Dockerfile`
