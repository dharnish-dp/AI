# Lesson 32 — ML Monitoring: Drift, Degradation, and Alerts

## Goal
Learn to monitor production ML models. Models degrade silently without monitoring.
Catching degradation early is the difference between a maintained system and a disaster.

## Prerequisites
Lesson 31 — Model Serving

## After This Lesson You Will Be Able To
- Detect data drift and model performance degradation
- Set up alerts before users notice problems
- Implement prediction logging for continuous evaluation
- Use Evidently AI for automated monitoring

---

## Why ML Monitoring Is Different from Software Monitoring

Software monitoring: is the server responding? Are there errors?
A buggy if-statement is obvious — it throws exceptions.

ML monitoring: is the model making good predictions?
A degraded model silently returns predictions that look valid but are wrong.

```
EXAMPLE:
  House price model trained in 2023.
  2024: Interest rates changed, market shifted.
  Model still runs, no errors, no alerts.
  But predictions are now $50,000 off on average.
  Nobody knows until customers complain.
```

---

## The Three Things to Monitor

```
1. DATA DRIFT
   Input features look different from training data distribution.
   → The model's inputs have changed, but it doesn't know.

2. PREDICTION DRIFT
   Model output distribution has changed.
   → Could be caused by data drift, or could be real (world changed).

3. PERFORMANCE DEGRADATION
   Actual accuracy/AUC/RMSE has gotten worse.
   → Ground truth required. Often delayed (labels take time to collect).
```

---

## Data Drift Detection

### Watch KS Statistic and PSI Get Computed, By Hand

The code below calls `stats.ks_2samp()` and, elsewhere, a PSI helper — don't let
those be black boxes. Both are simple enough to compute on 5-point samples.

**KS statistic — the biggest gap between two empirical CDFs:**

```
Reference sample: {1, 2, 3, 4, 5}        Current sample: {3, 4, 5, 6, 7}
(CDF at x = fraction of the sample that is ≤ x)

  x:          1     2     3     4     5     6     7
  CDF_ref:   0.2   0.4   0.6   0.8   1.0   1.0   1.0
  CDF_cur:   0.0   0.0   0.2   0.4   0.6   0.8   1.0
  |diff|:    0.2   0.4   0.4   0.4   0.4   0.2   0.0
                         ↑ largest gap = 0.4 = the KS statistic D
```

`D = 0.4` means: at the point where the two distributions disagree the most,
40% of one sample sits on one side of a threshold that only 0% (or some other
gap) of the other sample does. The larger D is, the more the current data has
visibly shifted away from what the model was trained on — this is the number
`ks_2samp` returns before it even computes a p-value.

**PSI — how much a feature's bucket proportions shifted:**

```
Feature bucketed into 2 ranges. Compare training-time % vs. this week's %:

  Bucket    ref%    cur%    ln(cur%/ref%)
  Low       0.50    0.30    ln(0.30/0.50) = ln(0.60) = -0.511
  High      0.50    0.70    ln(0.70/0.50) = ln(1.40) = +0.336

PSI = Σ (cur% - ref%) × ln(cur%/ref%)
    = (0.30-0.50)×(-0.511) + (0.70-0.50)×(0.336)
    = (-0.20)×(-0.511)     + (0.20)×(0.336)
    = 0.102 + 0.067 = 0.169

Interpretation:  PSI < 0.10 → stable   0.10-0.25 → moderate shift   > 0.25 → major shift
This feature (0.169) has drifted moderately — worth watching, not yet an emergency.
```

```python
from scipy import stats
import numpy as np

ref, cur = [1,2,3,4,5], [3,4,5,6,7]
D, p = stats.ks_2samp(ref, cur)
print(f"KS statistic: {D:.3f}")          # 0.400 — matches by hand

def psi(ref_pct, cur_pct):
    return sum((c - r) * np.log(c / r) for r, c in zip(ref_pct, cur_pct))
print(f"PSI: {psi([0.5, 0.5], [0.3, 0.7]):.3f}")   # 0.169 — matches by hand
```

```python
from scipy import stats
import numpy as np
import pandas as pd

class DataDriftDetector:
    def __init__(self, reference_data: pd.DataFrame, alert_threshold=0.05):
        self.reference = reference_data
        self.alert_threshold = alert_threshold
        self.numeric_cols = reference_data.select_dtypes(include='number').columns

    def detect_drift(self, current_data: pd.DataFrame) -> dict:
        results = {}
        drifted_features = []

        for col in self.numeric_cols:
            if col not in current_data.columns:
                continue

            ref = self.reference[col].dropna()
            cur = current_data[col].dropna()

            # Kolmogorov-Smirnov test: is the distribution the same?
            statistic, p_value = stats.ks_2samp(ref, cur)

            is_drifted = p_value < self.alert_threshold
            if is_drifted:
                drifted_features.append(col)

            results[col] = {
                'ks_statistic': round(statistic, 4),
                'p_value':      round(p_value, 6),
                'is_drifted':   is_drifted,
                'ref_mean':     round(ref.mean(), 4),
                'cur_mean':     round(cur.mean(), 4),
                'mean_shift':   round((cur.mean() - ref.mean()) / ref.std(), 4),  # in std units
            }

        results['_summary'] = {
            'total_features': len(self.numeric_cols),
            'drifted_count':  len(drifted_features),
            'drifted_features': drifted_features,
            'drift_detected': len(drifted_features) > 0
        }

        return results


# Usage
detector = DataDriftDetector(X_train_df)

# Run weekly or on each new batch
current_week_data = pd.read_csv('current_data.csv')
drift_report = detector.detect_drift(current_week_data)

if drift_report['_summary']['drift_detected']:
    send_alert(f"Drift detected in: {drift_report['_summary']['drifted_features']}")

print(f"Drifted features: {drift_report['_summary']['drifted_features']}")
```

---

## Prediction Logging — The Foundation

You can't monitor what you don't log.

```python
import uuid
import json
import logging
from datetime import datetime
from sqlalchemy import create_engine, Column, String, Float, JSON, DateTime
from sqlalchemy.orm import DeclarativeBase, Session

class Base(DeclarativeBase):
    pass

class PredictionLog(Base):
    __tablename__ = "prediction_logs"
    id              = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    timestamp       = Column(DateTime, default=datetime.utcnow)
    model_version   = Column(String)
    features_json   = Column(JSON)     # input features (for drift detection)
    prediction      = Column(Float)    # model output
    ground_truth    = Column(Float, nullable=True)   # filled in later when known
    latency_ms      = Column(Float)

engine = create_engine("postgresql://user:pass@localhost/predictions")
Base.metadata.create_all(engine)

# In your FastAPI prediction endpoint:
def log_prediction(features, prediction, model_version, latency_ms):
    with Session(engine) as session:
        log = PredictionLog(
            model_version=model_version,
            features_json=features,
            prediction=prediction,
            latency_ms=latency_ms
        )
        session.add(log)
        session.commit()
        return log.id

# Later: when ground truth becomes available, update the log
def update_ground_truth(log_id, actual_value):
    with Session(engine) as session:
        log = session.get(PredictionLog, log_id)
        if log:
            log.ground_truth = actual_value
            session.commit()
```

---

## Performance Monitoring with Ground Truth

```python
from sklearn.metrics import roc_auc_score, mean_absolute_error
import pandas as pd

class PerformanceMonitor:
    def __init__(self, baseline_metrics: dict):
        """
        baseline_metrics: metrics from test set at training time
        e.g. {'auc': 0.923, 'mae': 1250}
        """
        self.baseline = baseline_metrics
        self.alert_threshold = 0.05  # alert if metric drops by 5%

    def compute_metrics(self, df: pd.DataFrame) -> dict:
        """Compute metrics for rows where ground_truth is available."""
        labeled = df.dropna(subset=['ground_truth'])
        if len(labeled) < 100:
            return {"status": "insufficient_labels", "n_labeled": len(labeled)}

        metrics = {}
        if 'prediction' in labeled.columns and 'ground_truth' in labeled.columns:
            try:
                metrics['auc'] = roc_auc_score(labeled['ground_truth'],
                                                labeled['prediction'])
            except:
                pass
            metrics['mae'] = mean_absolute_error(labeled['ground_truth'],
                                                  labeled['prediction'])
        return metrics

    def check_degradation(self, current_metrics: dict) -> list:
        """Return list of degraded metrics."""
        issues = []
        for metric, current_value in current_metrics.items():
            if metric in self.baseline:
                baseline_value = self.baseline[metric]
                # For metrics where higher is better (AUC)
                if metric in ['auc', 'accuracy', 'f1']:
                    drop = (baseline_value - current_value) / baseline_value
                    if drop > self.alert_threshold:
                        issues.append({
                            "metric": metric,
                            "baseline": baseline_value,
                            "current": current_value,
                            "drop_pct": round(drop * 100, 2)
                        })
                # For metrics where lower is better (MAE, RMSE)
                elif metric in ['mae', 'rmse', 'mse']:
                    increase = (current_value - baseline_value) / baseline_value
                    if increase > self.alert_threshold:
                        issues.append({
                            "metric": metric,
                            "baseline": baseline_value,
                            "current": current_value,
                            "increase_pct": round(increase * 100, 2)
                        })
        return issues
```

---

## Evidently AI — Automated Monitoring Reports

Evidently generates professional HTML monitoring reports automatically.

```python
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, DataQualityPreset, ClassificationPreset

# Reference data = training set
reference_data = pd.read_csv('training_data.csv')

# Current data = this week's predictions
current_data = pd.read_csv('this_week_data.csv')

# Generate data drift report
data_drift_report = Report(metrics=[
    DataDriftPreset(),
    DataQualityPreset(),
])
data_drift_report.run(reference_data=reference_data, current_data=current_data)
data_drift_report.save_html("drift_report.html")

# If you have ground truth (for classification):
classification_report = Report(metrics=[
    ClassificationPreset(),
])
classification_report.run(
    reference_data=reference_data.dropna(subset=['target']),
    current_data=current_data.dropna(subset=['target']),
    column_mapping={"target": "target", "prediction": "prediction"}
)
classification_report.save_html("performance_report.html")
```

---

## Setting Up Alerts

```python
import smtplib
from email.mime.text import MIMEText
import requests

def send_slack_alert(webhook_url, message):
    """Send alert to Slack channel."""
    payload = {"text": f"🚨 ML Alert: {message}"}
    requests.post(webhook_url, json=payload)

def send_email_alert(recipient, subject, body):
    """Send email alert."""
    msg = MIMEText(body)
    msg['Subject'] = subject
    msg['From'] = 'ml-monitoring@company.com'
    msg['To'] = recipient

    with smtplib.SMTP('smtp.company.com', 587) as server:
        server.send_message(msg)

# Scheduled monitoring job (run daily via cron or Airflow)
def run_daily_monitoring():
    # Load recent data
    recent_data = load_recent_predictions(days=7)

    # Check drift
    drift_results = detector.detect_drift(recent_data)
    if drift_results['_summary']['drift_detected']:
        send_slack_alert(
            webhook_url=SLACK_WEBHOOK,
            message=f"Data drift detected in {drift_results['_summary']['drifted_features']}"
        )

    # Check performance (if labels available)
    metrics = monitor.compute_metrics(recent_data)
    issues  = monitor.check_degradation(metrics)
    if issues:
        send_slack_alert(
            webhook_url=SLACK_WEBHOOK,
            message=f"Model degradation: {issues}"
        )
```

---

## Summary

- Production models degrade silently — monitoring is mandatory, not optional
- Three things to monitor: data drift (inputs), prediction drift (outputs), performance (accuracy)
- Log every prediction with features, model version, latency → enables retroactive analysis
- KS test: statistical test for whether two distributions are the same (p < 0.05 → drift)
- Evidently: generates automated HTML reports for drift and performance
- Alert early and often — better to have false positives than to miss degradation

---

## Check Your Understanding — Q&A

### Q1. Your model has great AUC on the test set but degrades a month after deployment. No code changes. What's the first thing you check?

**Answer:** Input data distribution (data drift). Query your prediction logs, compare the
distribution of input features this month vs training data. Common causes: seasonal patterns
(winter vs summer data), external events (economy changed, new regulations), upstream data
pipeline change (new source format, new categories), population shift (different user segments
adopted the product). Use KS test or PSI (Population Stability Index) on each feature.
If a feature's PSI > 0.2, it's significantly drifted and likely causing degradation.

---

### Q2. You're monitoring a spam classifier. Spam tactics change every month. How do you set up monitoring without constant manual review?

**Answer:** Log a sample of predictions (5-10%) with human review labels. Use this to compute
weekly precision/recall on labeled sample. Set alert threshold at 5% drop from baseline.
Also monitor prediction distribution (% predicted spam) — sudden spike or drop indicates
the model is seeing fundamentally different data. Monitor input text features: avg length,
new domains appearing, vocabulary distribution shift. When degradation detected: collect
labeled examples from the failure period → fine-tune the model → deploy.

---

### Q3. What is the difference between data drift and concept drift?

**Answer:** Data drift: the input distribution P(X) changes. Features look different from
training data. Example: new customer segment starts using the product, their features are
out-of-distribution. Concept drift: the relationship between inputs and outputs P(Y|X)
changes. Even with same input distribution, the correct label for those inputs has changed.
Example: "bank" content that was previously legitimate is now spam due to regulation changes.
Data drift is detectable from inputs alone; concept drift requires ground truth labels
to detect — you only notice when measured accuracy drops.

---

### Q4. You want to log predictions but your model serves 10,000 requests/second. How do you handle logging at this volume?

**Answer:** Asynchronous, sampled logging. (1) Sample: log 1-5% of requests (100-500/sec is
manageable). Stratified sampling — ensure all output classes are represented.
(2) Async: push to a message queue (Kafka, Redis) in a background task; don't block the
request handler waiting for DB write. (3) Batch write: accumulate 1000 logs, write in one
DB transaction — 100× faster than individual inserts. (4) Use time-series database (InfluxDB,
TimescaleDB) for metrics, columnar storage (Parquet) for feature data — much more efficient
than row-oriented SQL for this access pattern.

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
