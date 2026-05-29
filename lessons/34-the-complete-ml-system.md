# Lesson 34 — The Complete ML System: Everything Connected

## Goal
See how all the pieces fit together in a real production ML system.
This lesson is the capstone — connecting every lesson into one coherent picture.

## Prerequisites
All previous lessons

## After This Lesson You Will Be Able To
- Design a complete ML system from data to monitoring
- Articulate the role of each component in the system
- Identify bottlenecks and failure modes at each layer
- Confidently architect an ML system in a real job or interview

---

## The Complete ML System Map

```
                        THE COMPLETE ML SYSTEM
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

LAYER 1 — DATA
  Raw Sources           →  Feature Engineering   →  Feature Store
  (DB, events, APIs)      (L11, L29)                (L29)
  
LAYER 2 — EXPERIMENTATION
  EDA                   →  Model Training         →  Experiment Tracking
                           (L05-L17)                 (L30)
                        →  Hyperparameter Tuning
                           (L08, L30)

LAYER 3 — MODEL
  Model Registry        →  Model Versioning       →  A/B Testing
  (L30)                    (L30)                     

LAYER 4 — SERVING
  Preprocessing         →  Model API              →  Load Balancer
  Pipeline (L29)           (L31)                     (L31)
  
LAYER 5 — MONITORING
  Data Drift (L32)      →  Performance (L32)      →  Alerting (L32)
  Prediction Logging       Ground Truth             Retraining Triggers

LAYER 6 — INFRASTRUCTURE
  Docker (Your Docker   →  Orchestration          →  GPU Cluster
  Course)                  (Kubernetes)               (L33)
```

---

## A Real System: Customer Churn Prediction

Let's walk through every component for a concrete production system.

### The Business Problem

```
Telecom company wants to predict which customers will cancel next month.
Sales team contacts at-risk customers with retention offers.

Model: classification — P(churn) per customer
Inputs: usage patterns, plan details, support history, billing
Output: churn probability (0-1)
Latency: batch overnight (not real-time)
Scale: 500,000 customers monthly
```

### Layer 1 — Data Pipeline

```python
# 1. Raw data from multiple sources
# Customer table:     customer_id, age, tenure, plan
# Usage table:        customer_id, month, calls, data_gb, sms
# Support table:      customer_id, tickets_count, last_ticket_date
# Billing table:      customer_id, monthly_bill, payment_on_time

# 2. Feature engineering (Lesson 11, 29)
def build_features(customer_id, cutoff_date):
    """Build features for one customer as of cutoff_date."""
    return {
        'tenure_months':       get_tenure(customer_id, cutoff_date),
        'avg_monthly_usage_3m': avg_usage(customer_id, cutoff_date, months=3),
        'usage_trend':         usage_trend(customer_id, cutoff_date),
        'support_tickets_6m':  ticket_count(customer_id, cutoff_date, months=6),
        'payment_on_time_pct': payment_rate(customer_id, cutoff_date, months=6),
        'days_since_last_call': days_since_support(customer_id, cutoff_date),
        'plan_price_tier':     get_plan_tier(customer_id, cutoff_date),
    }

# 3. Feature store: same function runs at training and serving time (Lesson 29)
```

### Layer 2 — Experimentation

```python
# Model training with experiment tracking (Lessons 07, 08, 10, 30)
import mlflow
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

mlflow.set_experiment("churn-prediction-v2")

configs = [
    {"n_estimators": 300, "max_depth": 5, "learning_rate": 0.05},
    {"n_estimators": 500, "max_depth": 6, "learning_rate": 0.01},
    # ... more configs
]

best_run_id, best_auc = None, 0
for config in configs:
    with mlflow.start_run():
        mlflow.log_params(config)
        model = GradientBoostingClassifier(**config)
        model.fit(X_train, y_train)
        auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
        mlflow.log_metric("val_auc", auc)
        mlflow.sklearn.log_model(model, "model",
                                  registered_model_name="churn-predictor")

        if auc > best_auc:
            best_auc = auc
            best_run_id = mlflow.active_run().info.run_id
```

### Layer 3 — Model Registry

```
Development → Staging → Production

  Training produces Model v1 → register in MLflow
  QA engineer tests v1 on holdout data → passes threshold
  Transition v1 to Production
  
  Next month: new features added → train Model v2
  Test v2 alongside v1 (A/B test)
  v2 is better → transition to Production, archive v1
```

### Layer 4 — Batch Prediction Pipeline

```python
# Monthly batch job (run overnight)
from fastapi import FastAPI
import mlflow.pyfunc
import pandas as pd

# Load production model
model = mlflow.pyfunc.load_model("models:/churn-predictor/Production")
preprocessor = ProductionPipeline.load("preprocessing_pipeline.pkl")

def run_batch_prediction():
    """Run predictions for all 500K customers."""
    customers = pd.read_sql("SELECT customer_id FROM customers WHERE active=TRUE",
                             engine)

    results = []
    for chunk_start in range(0, len(customers), 10000):
        chunk_ids = customers['customer_id'].iloc[chunk_start:chunk_start+10000]
        chunk_features = pd.DataFrame([
            build_features(cid, today) for cid in chunk_ids
        ])
        chunk_processed = preprocessor.transform(chunk_features)
        chunk_probs = model.predict(chunk_processed)

        for cid, prob in zip(chunk_ids, chunk_probs):
            results.append({'customer_id': cid, 'churn_prob': prob})

    # Save predictions
    df_results = pd.DataFrame(results)
    df_results['run_date'] = today
    df_results.to_sql('churn_predictions', engine, if_exists='replace')

    # Flag high-risk customers for sales team
    high_risk = df_results[df_results['churn_prob'] > 0.7]
    high_risk.to_csv('high_risk_customers.csv', index=False)
    print(f"High risk customers: {len(high_risk)}")
```

### Layer 5 — Monitoring

```python
# Every month after predictions, collect ground truth (did they actually churn?)
def update_ground_truth():
    # 30 days later: check which customers actually churned
    actual_churn = pd.read_sql("""
        SELECT customer_id, 1 as churned
        FROM churn_events
        WHERE event_date BETWEEN :run_date AND :run_date + interval '30 days'
    """, engine, params={"run_date": last_run_date})

    # Join predictions with actuals
    predictions = pd.read_sql("SELECT * FROM churn_predictions WHERE run_date=:d",
                               engine, params={"d": last_run_date})
    evaluation = predictions.merge(actual_churn, on='customer_id', how='left')
    evaluation['churned'] = evaluation['churned'].fillna(0)

    # Compute metrics
    auc = roc_auc_score(evaluation['churned'], evaluation['churn_prob'])
    print(f"Month AUC: {auc:.4f} (baseline: 0.923)")

    if auc < 0.88:  # 5% degradation threshold
        send_alert("Churn model degradation detected!")
        trigger_retraining()
```

---

## The ML System Lifecycle

```
                    MLOPS FLYWHEEL

New Data ──────────────────────────────────┐
    ↑                                       ↓
Monitoring ←── Production ←── Deployment   Training
    ↑               ↓             ↑          ↓
Alerts      Predictions      Registry   Experiment
    ↑                             ↑      Tracking
Degradation ─────────────────────┘
Detected
```

Every production ML system runs this cycle. The faster you can complete the loop
(data → model → production → monitoring → new training data), the better.

---

## What Separates Top 1% Engineers

The technical skills are necessary but not sufficient:

```
AVERAGE:
  Trains a model in a notebook
  Achieves good accuracy on test set
  Doesn't know if it works in production

GOOD:
  Knows most algorithms deeply
  Can evaluate models properly
  Can build a serving API

TOP 1%:
  1. SYSTEMS THINKING
     "What happens when the data changes next month?"
     "What's the failure mode if the feature store is down?"
     "How do we rollback if the model degrades?"

  2. PRACTICAL JUDGMENT
     "This problem doesn't need ML — a rule solves it"
     "The bottleneck is data quality, not the algorithm"
     "We should start with XGBoost, not transformers"

  3. FULL STACK ABILITY
     Can take a problem from raw data to monitored production
     Without needing different specialists for each layer

  4. COMMUNICATION
     Can explain to non-ML stakeholders what the model does and doesn't guarantee
     Can write code others can maintain
     Can justify technical decisions
```

---

## The Technology Stack Reference

```
DATA & FEATURES:
  Pandas, Polars                    — data manipulation (L29)
  Feature Store (Feast, custom)     — feature consistency (L29)
  Great Expectations / Pandera      — data validation (L29)

CLASSICAL ML:
  scikit-learn                      — algorithms, pipelines (L06-L11)
  XGBoost, LightGBM                 — gradient boosting (L08)

DEEP LEARNING:
  PyTorch                           — all deep learning (L12-L18)
  HuggingFace Transformers          — pretrained models (L19-L20)
  PEFT / TRL                        — fine-tuning (L24)

LLM & AI ENGINEERING:
  Anthropic/OpenAI API              — LLM calls (L25)
  LangChain, LlamaIndex             — application frameworks (L28)
  ChromaDB, Pinecone, pgvector      — vector databases (L27)

MLOPS:
  MLflow                            — experiment tracking + registry (L30)
  Weights & Biases                  — experiment tracking (L30)
  FastAPI                           — model serving (L31)
  Docker                            — containerization (your course)
  Evidently AI                      — monitoring (L32)

INFRASTRUCTURE:
  Docker + Kubernetes               — deployment
  Distributed training              — PyTorch DDP, FSDP (L33)
  Mixed precision                   — AMP (L33)
```

---

## Summary

You've now covered the complete AI/ML engineer's skill set:

```
MODULE 1: Math Foundations     → vocabulary and intuition
MODULE 2: Classical ML         → the algorithms used daily
MODULE 3: Deep Learning        → how neural networks work
MODULE 4: Transformers & LLMs  → the modern AI stack
MODULE 5: AI Engineering       → building with models
MODULE 6: MLOps                → getting models to production

This is what top-tier ML engineers know. You now have the foundation.
The rest is practice — build the projects, write the code, deploy the models.
```

---

## What to Do Next

```
1. COMPLETE THE 6 PROJECTS IN THIS REPOSITORY
   Each project applies multiple lessons to a real problem.
   Don't just read — build.

2. BUILD YOUR OWN PROJECT
   Pick a problem you care about.
   Take it from raw data to monitored production.
   This is your portfolio.

3. CONTRIBUTE TO OPEN SOURCE
   HuggingFace, LlamaIndex, and others welcome contributors.
   Reading and writing real production ML code is irreplaceable.

4. STAY CURRENT
   The field moves fast. Read:
   - arxiv.org (papers)
   - HuggingFace blog
   - Sebastian Raschka's newsletter
   - Chip Huyen's blog
   - Andrej Karpathy's YouTube

5. CERTIFICATIONS WORTH GETTING
   - AWS ML Specialty (cloud ML deployment)
   - Google Professional ML Engineer
   - DeepLearning.AI specializations
```

---

## Final Q&A — The Big Questions

### Q1. What is the most important thing to optimize in an ML project?

**Answer:** Data quality. Every study shows data quality matters more than algorithm choice.
Better features > better model. Clean data > more data. The Pareto 80/20 rule:
80% of model improvement comes from data work, 20% from model architecture/tuning.
The algorithms in this course are now commodities (sklearn/XGBoost/HuggingFace).
The competitive advantage is data understanding and engineering.

---

### Q2. When should you use ML vs rules vs LLMs vs fine-tuning?

**Answer:** 
- Rules: simple, deterministic, interpretable. Use when the logic is known and stable.
- Classical ML: tabular data, clear features, need fast inference, explainability required.
- LLMs (API): unstructured text/code, complex instructions, zero-shot generalization needed.
- Fine-tuning: specific style/behavior, hundreds of examples, inference speed matters.
- RAG: domain knowledge changes, need citations, grounding in specific documents.
Default: start with the simplest approach that meets requirements.

---

### Q3. You join a company and their ML model is performing poorly. What's your 90-day plan?

**Answer:** (1) First 30 days: understand the data, the model, the serving infrastructure, and
what "performing poorly" means quantitatively. Don't change anything yet. (2) Days 31-60:
identify the top 3 bottlenecks — usually data quality, feature engineering, or model staleness.
Fix the highest-impact one. (3) Days 61-90: instrument monitoring (if it doesn't exist),
set up experiment tracking, establish a baseline for future comparisons. Ship one improvement
with a proper evaluation. The #1 mistake: jumping to model architecture changes before
understanding the data and measuring correctly.

---

### Q4. What makes an ML engineer different from a data scientist?

**Answer:** An ML engineer focuses on production systems. Data scientists explore data, build
models, and produce insights. ML engineers take models and make them run reliably at scale:
designing the serving infrastructure, monitoring for degradation, automating retraining,
handling data pipelines, and ensuring the model works the same way in production as it did
in development. Many roles overlap, but the distinguishing skill of ML engineering is the
ability to operate at the intersection of machine learning and software engineering —
building systems that learn AND run in production without breaking.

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
