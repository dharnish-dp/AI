# Lesson 30 — Experiment Tracking: MLflow & Weights and Biases

## Goal
Learn to track ML experiments systematically. Without tracking, you lose results,
can't reproduce findings, and can't compare approaches. This is table stakes for
professional ML engineering.

## Prerequisites
Lesson 10 — Model Evaluation

## After This Lesson You Will Be Able To
- Track experiments with MLflow (open source, self-hosted)
- Use Weights & Biases for team-scale experiment tracking
- Register and version models with the MLflow Model Registry
- Compare experiments and reproduce the best run

---

## Why Experiment Tracking?

```
Without tracking:
  "I think it was max_depth=7 and lr=0.05, or was it max_depth=5?
   Anyway, it was 92% accuracy. Or maybe 91%? Let me retrain..."

With tracking:
  "Run #47: max_depth=7, lr=0.05, AUC=0.921, trained on 2025-05-01, seed=42.
   Reproduce with: mlflow runs reproduce run-id-abc123"
```

Every experiment = unique configuration → log everything → compare → pick the best.

---

## MLflow — Open Source Experiment Tracking

```
Four core concepts:
  Experiments:  a group of related runs (e.g., "house price prediction")
  Runs:         one experiment execution with specific hyperparameters
  Parameters:   hyperparameters (logged at start)
  Metrics:      performance scores (logged during/after training)
  Artifacts:    files saved with the run (model, plots, data samples)
```

### Full Training Loop with MLflow

```python
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification
import pandas as pd
import matplotlib.pyplot as plt

X, y = make_classification(n_samples=5000, n_features=20, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Set experiment name
mlflow.set_experiment("random-forest-experiment")

# Configure tracking server (local by default, or remote URI)
# mlflow.set_tracking_uri("http://your-mlflow-server:5000")

def train_and_log(n_estimators, max_depth, min_samples_leaf):
    with mlflow.start_run():
        # Log parameters
        mlflow.log_params({
            "n_estimators":    n_estimators,
            "max_depth":       max_depth,
            "min_samples_leaf": min_samples_leaf,
            "train_size":      len(X_train),
            "n_features":      X.shape[1],
        })

        # Train model
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            n_jobs=-1,
            random_state=42
        )
        model.fit(X_train, y_train)

        # Evaluate
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "roc_auc":  roc_auc_score(y_test, y_proba),
            "f1":       f1_score(y_test, y_pred),
        }

        # Log metrics
        mlflow.log_metrics(metrics)

        # Log feature importances as a chart
        importances = pd.Series(model.feature_importances_).sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(10, 4))
        importances.head(10).plot.bar(ax=ax)
        ax.set_title("Top 10 Feature Importances")
        mlflow.log_figure(fig, "feature_importance.png")
        plt.close()

        # Log the model
        mlflow.sklearn.log_model(model, artifact_path="model",
                                  registered_model_name="random-forest-classifier")

        run_id = mlflow.active_run().info.run_id
        print(f"Run {run_id}: AUC={metrics['roc_auc']:.4f}")
        return run_id, metrics['roc_auc']

# Run multiple experiments
configs = [
    (100, 5,   1),
    (100, 10,  1),
    (200, 10,  1),
    (200, 10,  5),
    (500, None, 1),   # None = unlimited depth
]

results = []
for n_est, depth, min_leaf in configs:
    run_id, auc = train_and_log(n_est, depth, min_leaf)
    results.append({"run_id": run_id, "n_estimators": n_est,
                    "max_depth": depth, "auc": auc})

best = max(results, key=lambda x: x['auc'])
print(f"\nBest run: {best['run_id']} with AUC={best['auc']:.4f}")
```

### MLflow UI

```bash
# Start the MLflow UI
mlflow ui --port 5000
# Open http://localhost:5000

# View all experiments, compare runs, download artifacts
# Sort by any metric, filter by parameter values
```

### Reproducing a Run

```python
# Load any logged model by run ID
run_id = "abc123..."
model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
predictions = model.predict(X_new)

# Or load by model name + version from registry
model = mlflow.pyfunc.load_model("models:/random-forest-classifier/Production")
```

---

## Weights & Biases (W&B) — Team-Scale Tracking

W&B provides richer visualizations and better team collaboration than MLflow.

```python
import wandb
import torch
import torch.nn as nn

# Initialize a run
wandb.init(
    project="my-neural-net",
    name="experiment-1",
    config={
        "learning_rate": 1e-3,
        "epochs": 50,
        "batch_size": 64,
        "architecture": "MLP",
        "hidden_dim": 256,
    }
)

# Access config values
config = wandb.config
model = nn.Sequential(
    nn.Linear(784, config.hidden_dim),
    nn.ReLU(),
    nn.Linear(config.hidden_dim, 10)
)
optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

# Training loop with W&B logging
for epoch in range(config.epochs):
    train_loss = train_one_epoch(model, optimizer)
    val_loss, val_acc = evaluate(model)

    # Log metrics — visible in real-time on wandb.ai
    wandb.log({
        "train/loss": train_loss,
        "val/loss":   val_loss,
        "val/accuracy": val_acc,
        "epoch":      epoch,
    })

# Log final model
wandb.save("model.pt")
torch.save(model.state_dict(), "model.pt")

wandb.finish()
```

### W&B Sweeps — Automated Hyperparameter Search

```python
import wandb

sweep_config = {
    "method": "bayes",    # bayesian optimization (or "grid", "random")
    "metric": {
        "name": "val/loss",
        "goal": "minimize"
    },
    "parameters": {
        "learning_rate": {
            "distribution": "log_uniform_values",
            "min": 1e-5,
            "max": 1e-2
        },
        "hidden_dim": {
            "values": [128, 256, 512]
        },
        "dropout": {
            "distribution": "uniform",
            "min": 0.1,
            "max": 0.5
        }
    }
}

def train_sweep():
    with wandb.init() as run:
        config = wandb.config
        model = build_model(config.hidden_dim, config.dropout)
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
        for epoch in range(50):
            val_loss = train_and_eval(model, optimizer)
            wandb.log({"val/loss": val_loss})

sweep_id = wandb.sweep(sweep_config, project="hyperparameter-search")
wandb.agent(sweep_id, function=train_sweep, count=50)
# Runs 50 trials with Bayesian optimization, shows results in W&B dashboard
```

---

## MLflow Model Registry — Model Lifecycle Management

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()

# Register model from a run
run_id = "abc123..."
model_uri = f"runs:/{run_id}/model"
mv = mlflow.register_model(model_uri, "churn-predictor")
print(f"Version: {mv.version}")   # 1

# Transition to Staging after QA
client.transition_model_version_stage(
    name="churn-predictor",
    version=1,
    stage="Staging",
    archive_existing_versions=False
)

# After testing in staging, promote to Production
client.transition_model_version_stage(
    name="churn-predictor",
    version=1,
    stage="Production",
    archive_existing_versions=True   # archive old production version
)

# In your serving code: always load the production version
model = mlflow.pyfunc.load_model("models:/churn-predictor/Production")
```

```
MODEL LIFECYCLE STAGES:
  None → Staging → Production → Archived

  None:       newly registered, under evaluation
  Staging:    tested, waiting for production approval
  Production: currently serving predictions
  Archived:   retired, replaced by newer version
```

---

## What to Log (Checklist)

```
ALWAYS LOG:
  ✅ All hyperparameters (every tunable setting)
  ✅ Final metrics (test accuracy, AUC, RMSE, etc.)
  ✅ Data version/hash (what data was used)
  ✅ Training duration
  ✅ Git commit hash (what code version)
  ✅ Random seeds
  ✅ Model file

OPTIONAL BUT USEFUL:
  📊 Training loss curve (by epoch)
  📊 Confusion matrix as image
  📊 Feature importances
  📊 Sample predictions (input → predicted → true)
  📊 Precision-recall curve, ROC curve
  📊 Learning curves (train vs val by dataset size)
```

---

## Summary

- Experiment tracking is non-optional in professional ML
- MLflow: open source, self-hosted, great for individual/small teams
- W&B: richer UI, better team features, cloud-hosted, paid for large teams
- Always log: hyperparameters + metrics + artifacts + data version + code version
- Model registry: tracks model versions through Staging → Production lifecycle
- Reproducing past results requires saving everything, not just the model

---

## Check Your Understanding — Q&A

### Q1. You found a model from 3 months ago that performed best. You want to reproduce it. What do you need?

**Answer:** Code version (git commit hash), data version (dataset used + snapshot), all
hyperparameters (exact values), random seeds, environment (Python/library versions).
If you used MLflow, all of this is in the run record. Without tracking: you need all this
from memory or notes, which is usually incomplete. This is the core argument for tracking
— reproducibility requires saving everything at the time of the run, not trying to recall later.

---

### Q2. Your W&B training curves show val/loss decreasing steadily but then suddenly spiking at epoch 30. What happened?

**Answer:** A sudden spike usually means: (1) Learning rate warmup ended and the lr jumped
(check lr schedule). (2) A particularly bad batch skewed the gradient (check for outliers
in training data). (3) Gradient explosion — add gradient clipping. (4) The val dataset
happened to contain hard examples (check if spike is consistent across multiple runs).
(5) A checkpoint was loaded incorrectly (if resuming from checkpoint). W&B's per-step
logging helps pinpoint which batch/epoch caused the spike.

---

### Q3. Two engineers trained models last week. Both claim ~92% accuracy. How do you determine which is actually better?

**Answer:** Compare in the experiment tracking system: (1) Was evaluation done on the same
test set? (2) Are the metrics computed the same way (same threshold, same class weights)?
(3) What was the variance across CV folds — 92.0 ± 0.3 is very different from 92.0 ± 2.1.
(4) Which model is faster at inference? (5) Which is simpler/more maintainable? Tracking
makes these comparisons objective — click "compare runs" in MLflow or W&B, see all
parameters and metrics side by side. Without tracking, these comparisons are unreliable.

---

### Q4. Why is logging the git commit hash important for reproducibility?

**Answer:** Models aren't just hyperparameters — they're also code. The same hyperparameters
run on different versions of your preprocessing code, training loop, or feature engineering
can produce very different models. The git commit hash links the run to the exact code state.
When you want to reproduce a result or debug a regression, you can checkout that commit
and know you're running the exact same code that produced the original result. Without the
commit hash, "same hyperparameters" + "different code" = mystery why results differ.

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
