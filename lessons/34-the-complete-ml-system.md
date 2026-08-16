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

### Sizing the System — A Worked Capacity Example

Reading the batch pipeline code above, it's easy to skip past "500,000 customers monthly" as
just a number in the business description. Top 1% engineers convert it into a capacity plan
before writing any code, because it determines whether the architecture above is even feasible.

**Step 1 — Feature-building throughput.** Suppose `build_features(customer_id, cutoff_date)`
issues ~4 SQL queries (usage, support, billing, plan lookup) averaging 8ms round-trip each when
run against a warm connection pool:

```
Time per customer (sequential queries) = 4 × 8ms = 32ms
Total for 500,000 customers, single-threaded = 500,000 × 32ms = 16,000,000ms = 16,000s ≈ 4.44 hours
```

That alone risks blowing an overnight batch window (say, a 3-hour window before the sales team
needs the file). **Step 2 — parallelize.** The code chunks customers into groups of 10,000; if
you run `chunk_size=10,000` chunks across `W=16` parallel workers (threads or processes), each
worker handles `500,000/16 = 31,250` customers:

```
Time per worker = 31,250 × 32ms = 1,000,000ms = 1,000s ≈ 16.7 minutes
```

Well within the 3-hour window — but this assumes the database can sustain `16 workers × (1
query every 8ms) ≈ 2,000 queries/sec` without becoming the bottleneck itself; if the DB's
connection pool caps at 200 concurrent connections, `16 workers × 4 queries in flight ≈ 64`
concurrent connections is fine, but scaling workers further without also scaling the DB pool
would hit a wall — the capacity plan for the *feature layer* has to account for the *data layer*'s
limits, not just compute.

**Step 3 — model inference throughput.** A GradientBoostingClassifier with 300 trees predicting
on a batch of 10,000 rows takes, say, 400ms (a reasonable order of magnitude for tree ensembles
on tabular data of this size):

```
500,000 customers / 10,000 per chunk = 50 chunks
50 chunks × 400ms = 20,000ms = 20s total inference time
```

Inference is negligible (20s) compared to feature building (16.7 min per worker) — this tells
you where to spend optimization effort: parallelizing/caching feature queries, not the model.

**Step 4 — monitoring statistical power.** From Lesson 32: `SE(p̂) = sqrt(p(1-p)/n)`. With
`n = 500,000` monthly-scored customers and true churn rate `p ≈ 0.03` (3%, typical for telecom),
`SE = sqrt(0.03×0.97/500,000) = sqrt(0.0291/500,000) = sqrt(0.0000000582) ≈ 0.000241`, i.e. a
95% CI half-width of `1.96 × 0.000241 ≈ 0.00047` — under half a percentage point. At this scale,
even a genuinely tiny 1-point AUC regression is easily statistically detectable; the monitoring
threshold of "AUC < 0.88" (a 4.3-point drop from the 0.923 baseline) is set far above the noise
floor on purpose, trading detection speed for a very low false-alarm rate given how costly an
unnecessary retrain-and-redeploy cycle is.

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

## Failure Modes & Production War Stories

These are cross-layer failures — the kind that only appear once experiment tracking, serving,
monitoring, and infrastructure are all connected, which is exactly what this capstone lesson
is about.

- **A model promoted to Production in the registry (Lesson 30) broke the batch pipeline's
  schema contract (Lesson 31/34) because CI only tested the API layer, not the batch layer.**
  Model v2 added a new required input feature (`usage_trend`), and the FastAPI serving layer's
  Pydantic schema was updated to require it — but the monthly batch job's `build_features()`
  function (a separate code path, not the serving code) was never updated, so
  `preprocessor.transform(chunk_features)` for 500,000 customers failed with a `KeyError` at
  2am, and the sales team had no high-risk-customer file for the month. Diagnosis: the failure
  was invisible until the sales team asked where the file was — no alert existed for "batch job
  didn't run" because monitoring (Lesson 32) was built for the API's `/health` endpoint, not the
  cron-scheduled batch job. Fix: batch jobs need their own liveness monitoring ("did this job
  complete successfully by 6am") independent of API health checks, and schema changes must be
  validated against *every* consumer of the feature-building code, not just the one that was
  touched most recently.
- **Retraining was triggered automatically by the monitoring alert (Lesson 32), but the new
  model was registered and auto-promoted without going through the Staging gate (Lesson 30),
  and it was worse.** The `trigger_retraining()` call in the monitoring code kicked off a
  pipeline that trained on the latest month of data and, on success, called
  `transition_model_version_stage(..., stage="Production")` directly — skipping the manual QA
  step that would normally catch a model trained on a month with an unusual data quality issue
  (a billing system outage had corrupted `payment_on_time_pct` for 15% of customers that month).
  AUC on the automatically-retrained model was actually 0.79 (worse than the 0.88 that triggered
  the retrain), but nothing checked the *new* model's quality before promoting it — the alert
  logic assumed "retrained implies improved." Diagnosis: next month's monitoring cycle showed
  AUC had gotten *worse*, not better, after the "fix." Fix: automated retraining pipelines must
  always land in Staging first and be evaluated against a fixed holdout before any promotion,
  automated or manual — "retrained" and "improved" are not synonyms.
- **Distributed training (Lesson 33) checkpoint format changed between training runs, breaking
  the serving layer's model-loading code months later.** A model trained with FSDP saved a
  sharded checkpoint format; a later model (same architecture, retrained with plain DDP after
  the team downsized the training cluster) saved a standard unsharded checkpoint. The serving
  code's model-loading function had been written and tested only against the FSDP-shaped
  checkpoint and silently loaded the DDP checkpoint's weights into the wrong tensor shapes for
  a few layers (due to a shape-broadcasting quirk that didn't error, just mis-assigned weights),
  producing a model that ran without error but had garbage predictions for a specific feature
  interaction. Diagnosis: aggregate accuracy on the serving side dropped ~3 points, invisible
  compared to the noise floor discussed in the capacity example above, but flagged by segment-
  level monitoring (Lesson 32's lesson: aggregate metrics hide segment-specific regressions).
  Fix: model artifacts should be validated with a small deterministic "canary" input whose
  expected output is checked at every load, in every environment — not just format-checked.
- **Experiment tracking (Lesson 30) and serving (Lesson 31) disagreed on which preprocessing
  pipeline version was "the" production one, because they were versioned independently.** MLflow
  tracked model versions rigorously, but `preprocessing_pipeline.pkl` was just a file copied
  manually into the serving Docker image, with no version tag linking it to the specific MLflow
  run that trained the model it was paired with. An engineer updated the preprocessing pickle
  (fixing a bug) without retraining the model, deployed it, and got predictions computed with
  training-time features processed one way and serving-time features processed a different way
  — the exact "training/serving skew" that feature stores exist to prevent (Lesson 29), but this
  system's feature store discipline had eroded at the preprocessing-pickle layer specifically.
  Diagnosis: offline eval (using the correctly-paired pickle) showed AUC 0.923; online monitoring
  showed effective AUC around 0.85 — a gap that pointed straight at train/serve skew once
  someone diffed the two pickle files byte-for-byte. Fix: version and log the preprocessing
  pipeline as an MLflow artifact *tied to the run*, and have the serving startup code load both
  the model and its paired preprocessor from the same run ID, never from two independently
  managed files.
- **Autoscaling infrastructure (Lesson 33/31) and the batch inference job (this lesson) competed
  for the same GPU pool, causing the monthly batch job to silently run 6x slower.** The churn
  model itself was a lightweight GradientBoostingClassifier (CPU-only), but a *different* team's
  real-time recommendation model shared the same Kubernetes node pool and autoscaling policy,
  and a traffic spike on the recommendation service triggered aggressive node autoscaling that
  starved the batch job's CPU requests (no resource quotas were set on the batch job's pod).
  Diagnosis: the batch job that normally completed in ~17 minutes (per the capacity plan above)
  took 108 minutes that month, still finishing within the 3-hour window but eating the entire
  safety margin with no alert since it technically "succeeded." Fix: set explicit CPU/memory
  resource requests and limits on every scheduled job, and separately, alert on job *duration*
  drift (not just success/failure) so a 6x slowdown that still technically succeeds gets caught
  before it eventually doesn't.

---

## Interview-Level Drills

### Q5. Design the retraining trigger for the churn model end to end. What exact condition fires it, and what three things must happen before the retrained model reaches production?

**Answer:** The trigger condition, concretely: after ground truth is joined (30 days post-
prediction), compute AUC on that month's cohort; if `AUC < 0.88` (the 5%-relative-drop threshold
off the 0.923 baseline, chosen using the statistical-power argument from the capacity example —
at n≈500K the noise floor is ~0.0005, so a 4.3-point drop is unambiguously real, not noise), fire
`trigger_retraining()`. Three gates before production, matching the war story above: (1) the
retrained model must be evaluated on a *fixed, versioned* holdout set (not just "this month's
data," which may itself be corrupted — the billing-outage failure mode) and must beat both the
current production model's AUC and a minimum absolute bar; (2) it must land in Staging, not
Production, and pass an automated canary/shadow-traffic check comparing its predictions against
the current production model's on the same inputs; (3) promotion requires the paired
preprocessing pipeline to be versioned and logged together with the model (never a separately
managed pickle file), closing the train/serve skew gap from the war stories.

---

### Q6. Your CFO asks: "Why does this ML system need a feature store, a model registry, AND a monitoring system — isn't that redundant?" Give a systems-level answer.

**Answer:** They fail independently and catch different classes of bugs, which is exactly why
collapsing them causes the cross-layer failures above. The feature store guarantees training-time
and serving-time feature computation are identical (prevents train/serve skew — a *code*
correctness problem). The model registry guarantees you always know which model version is
running where and can roll back deterministically (a *deployment* correctness problem — without
it, "which model produced this prediction" becomes unanswerable months later). Monitoring
guarantees you find out when the *world* changes even though the code and deployment are both
still "correct" — a model can be perfectly deployed, using perfectly consistent features, and
still degrade because customer behavior shifted (concept drift). Removing any one of the three
doesn't make the corresponding failure mode go away; it just makes it invisible until a customer
or the CFO notices.

---

### Q7. Walk through, with numbers, why the churn system's batch architecture (overnight, 3-hour window) would break if the business requirement changed to "real-time churn scoring on login."

**Answer:** The capacity example computed feature-building at ~32ms/customer (4 sequential
DB queries × 8ms) and a full pipeline throughput of ~31,250 customers per worker per 16.7
minutes when parallelized across 16 workers — that's a *batch* throughput number, achieved by
amortizing fixed overhead across a huge queue of work with no per-request latency requirement.
Real-time scoring on login needs sub-200ms p99 (per Lesson 31's serving latency norms), but the
same 32ms of sequential DB round-trips *per request* (not amortized) already eats 16% of that
budget before the model even runs, and unlike the batch case there's no opportunity to overlap
40+ requests' DB queries into one connection-pool-efficient burst — each login is an independent
request needing its own low-latency feature lookup. This is precisely the argument for a real
feature store with a low-latency online store (e.g., Redis-backed, sub-5ms lookups) rather than
the batch system's direct-SQL `build_features()` — the batch architecture's throughput numbers
don't translate to the latency numbers a real-time requirement demands; they're optimizing
different objectives (total throughput vs per-request latency).

---

### Q8. A new engineer proposes replacing GradientBoostingClassifier with a fine-tuned LLM for churn prediction because "LLMs are more accurate now." How do you evaluate this proposal using the framework from this lesson?

**Answer:** Apply the "ML vs rules vs LLMs" decision framework from Q2 above plus the capacity
math: churn prediction here is tabular data (usage, billing, support features) with a stable,
well-understood feature set — exactly the profile where classical ML (GBM) already gets AUC
0.923 and where LLMs offer no structural advantage (they don't have an inherent edge on
structured numeric feature interactions the way they do on unstructured text). Concretely check
the cost/latency tradeoff: the current batch inference step processes 500,000 customers in ~20
seconds total (Step 3 of the capacity example); an LLM-based scorer, even served efficiently,
would likely add 2-3 orders of magnitude more compute per customer for the batch job, turning a
20-second step into potentially hours, with no offsetting accuracy gain on a problem type where
GBMs are already near the ceiling. The right question isn't "are LLMs more accurate in general"
but "is there evidence LLMs beat 0.923 AUC *on this specific tabular problem*" — and the answer
is almost certainly no, making this a "practical judgment" failure (Q2's top-1%-engineer trait)
rather than a technical one.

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
