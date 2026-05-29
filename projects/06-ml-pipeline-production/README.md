# Project 06 — ML Pipeline in Production

## What You Build
A complete, production-grade ML system with training, serving, monitoring, and alerts.
This project brings everything together: the Docker skills you have + all of ML.

## Skills Applied
Lessons 11 (features), 29 (pipelines), 30 (MLflow), 31 (serving), 32 (monitoring), Docker

## The Task
Build a customer churn prediction system end-to-end:
- Feature engineering pipeline
- Model training with experiment tracking
- FastAPI serving with Docker
- Automated monitoring and drift detection
- Retraining trigger when performance degrades

## What You Build Step by Step

### Step 1: Data Pipeline
- Synthetic customer dataset (500K customers, 12 months)
- Feature engineering: usage trends, payment history, tenure
- Reproducible preprocessing pipeline saved as pkl
- Data validation with Pandera schema

### Step 2: Training
- XGBoost with MLflow tracking
- Hyperparameter search (RandomizedSearchCV)
- Register best model in MLflow model registry
- Transition to Staging → Production

### Step 3: Serving
- FastAPI endpoint: POST /predict (single + batch)
- Load model from MLflow registry on startup
- Prediction logging to PostgreSQL
- /health and /metrics endpoints

### Step 4: Monitoring
- Weekly drift report (Evidently AI)
- Performance monitoring when ground truth arrives
- Slack/email alerts on degradation
- Automated retraining trigger

### Step 5: Full Docker Compose Stack

```yaml
services:
  mlflow:            # experiment tracking
  postgres:          # prediction logs
  model-api:         # FastAPI serving
  monitoring:        # Evidently scheduled reports
  grafana:           # dashboards
  prometheus:        # metrics collection
```

## Expected Results
- Fully dockerized system: `docker-compose up` starts everything
- MLflow UI at :5000, Grafana at :3000, API at :8000
- Model achieves AUC ~0.85 on synthetic data
- Monitoring detects intentional drift after 30 days

## Setup

```bash
docker compose up   # that's it — everything runs in containers
```

## Files to Create
- `data/generate_data.py` — synthetic dataset generation
- `train/train.py` — training + MLflow
- `serve/app.py` — FastAPI
- `serve/Dockerfile`
- `monitor/monitor.py` — weekly drift check
- `docker-compose.yml`
- `grafana/dashboards/` — pre-built dashboards
