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

## Comparing Runs Rigorously: Is 92.3% Actually Better Than 91.8%?

Experiment tracking gives you the numbers side by side, but a dashboard doesn't tell you
whether a metric difference is real or noise. This is where most "the new run is better"
claims fall apart under scrutiny.

### Deriving a Confidence Interval for Accuracy

Accuracy on a test set of size `n` is a sample mean of `n` independent Bernoulli trials
(correct = 1, incorrect = 0). If the true accuracy is `p`, the sample accuracy `p̂` has:

```
E[p̂] = p
Var(p̂) = p(1-p) / n        (variance of a Bernoulli mean over n trials)
SE(p̂) = sqrt(p(1-p) / n)   (standard error)
```

By the Central Limit Theorem, for large `n`, `p̂` is approximately Normal(p, SE²). A 95%
confidence interval is:

```
CI = p̂ ± 1.96 · SE(p̂) = p̂ ± 1.96 · sqrt(p̂(1-p̂) / n)
```

**Worked example.** Run A: 923/1000 correct → p̂_A = 0.923. Run B: 918/1000 correct → p̂_B = 0.918.

```
SE_A = sqrt(0.923 × 0.077 / 1000) = sqrt(0.0710710 / 1000) = sqrt(0.0000710710)
     = 0.008431

SE_B = sqrt(0.918 × 0.082 / 1000) = sqrt(0.0752760 / 1000) = sqrt(0.0000752760)
     = 0.008676

CI_A = 0.923 ± 1.96 × 0.008431 = 0.923 ± 0.01652  → [0.9065, 0.9395]
CI_B = 0.918 ± 1.96 × 0.008676 = 0.918 ± 0.01700  → [0.9010, 0.9350]
```

The intervals overlap by roughly [0.9065, 0.9350] — a 2.8-point gap in point estimates sits
entirely inside overlapping 95% CIs. **You cannot conclude Run A is better from this alone.**

### The Correct Test: Paired, Not Independent

Both models were scored on the *same* 1000 test examples, so their errors are correlated —
treating them as two independent samples throws away information and inflates the apparent
uncertainty. The right tool is **McNemar's test**, built on the 2×2 disagreement table:

```
                    Model B correct   Model B wrong
Model A correct          n11              n10
Model A wrong            n01              n00
```

Only the discordant cells (`n10`, `n01`) matter — cases where the models disagree. Under the
null hypothesis (both models equally likely to be right when they disagree), `n10` follows
Binomial(n10+n01, 0.5). McNemar's chi-square statistic (with continuity correction):

```
χ² = (|n10 - n01| - 1)² / (n10 + n01)
```

**Worked example.** Suppose out of 1000 examples: A correct & B correct = 895, A correct &
B wrong = 28, A wrong & B correct = 23, A wrong & B wrong = 54. Check: 895+28+23+54 = 1000. ✓
Accuracy_A = (895+28)/1000 = 0.923 ✓. Accuracy_B = (895+23)/1000 = 0.918 ✓.

```
n10 = 28 (A right, B wrong), n01 = 23 (A wrong, B right)
χ² = (|28 - 23| - 1)² / (28 + 23) = (5 - 1)² / 51 = 16 / 51 = 0.3137
```

Compare to the chi-square critical value at 1 degree of freedom, α=0.05: 3.841. Since
0.3137 < 3.841, **fail to reject the null** — the 0.5-point accuracy difference between
Run A and Run B is statistically indistinguishable from noise given only 51 discordant
examples. You'd need roughly `n10+n01 ≈ 200` discordant cases at this effect size
(|n10-n01|/(n10+n01) ≈ 0.1) to reach significance — meaning a test set an order of magnitude
larger, or a genuinely bigger effect.

**Practical rule:** log every prediction (not just aggregate metrics) so McNemar's test or a
paired bootstrap can be run after the fact. Comparing only `roc_auc: 0.921` vs `roc_auc: 0.918`
in the MLflow UI, with no access to per-example predictions, throws away the ability to ever
answer "is this real?"

---

## Summary

- Experiment tracking is non-optional in professional ML
- MLflow: open source, self-hosted, great for individual/small teams
- W&B: richer UI, better team features, cloud-hosted, paid for large teams
- Always log: hyperparameters + metrics + artifacts + data version + code version
- Model registry: tracks model versions through Staging → Production lifecycle
- Reproducing past results requires saving everything, not just the model
- A metric difference between two runs is not "real" until you check it against sampling
  noise (CI overlap, McNemar's test, or a paired bootstrap) — dashboards show numbers, not significance

---

## Failure Modes & Production War Stories

- **Lost lineage after a silent schema change.** A feature pipeline renamed `user_age` →
  `age_years` upstream. MLflow kept logging `n_features: 20` for every run, so nothing looked
  wrong in the tracking UI — but three weeks of runs were silently training on a `NaN`-filled
  column because the training code's hardcoded feature list still referenced the old name and
  pandas returned `NaN` for the missing key instead of erroring. Diagnosis: someone tried to
  reproduce a 6-week-old "best run" and got AUC 0.71 instead of the logged 0.89; diffing the
  actual `X_train.columns` (logged as an artifact, not just a parameter) against the current
  pipeline's output revealed the renamed column. Fix: log the full resolved feature list and a
  hash of the training dataframe's schema (column names + dtypes) as a run tag, not just a
  feature *count* — a count can't catch a rename.
- **Artifact storage blew up to 4TB in six months.** Every run logged a full model checkpoint
  (240MB for a mid-size gradient-boosted model) plus SHAP plots for all 500 sweep trials of
  every W&B sweep. At ~15 sweeps/week × 50 trials/sweep × 240MB, that's 15×50×240MB ≈ 180GB/week,
  ~4.3TB over 6 months — matching what was observed. Diagnosis: cloud storage bill review, then
  `du -sh` on the MLflow artifact root showed 92% of bytes were low-value hyperparameter-sweep
  trials nobody ever re-loaded. Fix: only log full model artifacts for the top-k trials per
  sweep (by validation metric) and only log lightweight metrics + params for the rest; add a
  90-day TTL/archival policy for non-promoted runs.
- **A "reproduced" run gave different results because the random seed was set in the wrong
  place.** `random_state=42` was passed to `RandomForestClassifier`, and logged as a parameter,
  but the train/test split used `train_test_split(X, y, test_size=0.2)` with no `random_state`
  — so every re-run got a *different* 80/20 split, and the "same" config produced AUC ranging
  from 0.906 to 0.931 across reruns (a 2.5-point spread, larger than the 0.5-point gap
  engineers were trying to declare significant in the earlier section). Diagnosis: rerunning the
  exact logged parameters twice and getting different metrics immediately flags "not everything
  that affects the result is logged." Fix: seed *every* source of randomness (split, model init,
  data shuffling, sampling) and log all seeds as parameters, not just the model's.
- **Model registry stage collision during a rollout.** Two engineers each ran
  `transition_model_version_stage(..., stage="Production", archive_existing_versions=True)`
  within the same hour for the same model name — the second call archived the first engineer's
  version before serving infra had picked it up, so the serving layer's next model-refresh pull
  returned a version that pointed at `Archived`, and requests to `models:/churn-predictor/Production`
  started failing with "no version in stage Production" for ~6 minutes. Diagnosis: correlating
  the serving error timestamps with `MlflowClient` audit-log transition timestamps showed the
  race. Fix: promotions go through a single CI job (one writer), and serving code falls back to
  the last successfully-loaded version on registry lookup failure instead of erroring immediately.
- **W&B sweep cost blew past budget because early stopping wasn't wired into the sweep agent.**
  A Bayesian sweep configured for 50 trials at ~40 min/trial (33 hours of GPU time budgeted) ran
  50 *full* 50-epoch trials even though `val/loss` had plateaued by epoch 15 for most
  configurations — because the sweep only read the final logged metric, not a per-step early-stop
  signal. Actual cost: 50 × 50 epochs × ~50s/epoch ≈ 34.7 GPU-hours instead of an achievable
  ~11.5 GPU-hours (50 × ~15 epochs × 50s) with early stopping — a 3x overspend. Fix: use
  `wandb.log()` every epoch and add a Hyperband/ASHA early-termination policy to the sweep config
  so poorly-performing trials are killed early.

---

## Interview-Level Drills

### Q5. Two models score 88.4% and 87.9% accuracy on the same 2,000-example test set. Walk through exactly how you'd determine if this difference is meaningful.

**Answer:** First reject the naive "compute two independent CIs and see if they overlap"
approach as too conservative here — since both models are scored on the *same* examples,
their correct/incorrect calls are correlated, and an independent-samples test wastes that
correlation. Build the 2×2 discordance table (both right / A right B wrong / A wrong B right /
both wrong) from the paired predictions. Apply McNemar's test:
`χ² = (|n10 - n01| - 1)² / (n10 + n01)`, compare against the χ²(1) critical value (3.841 at
α=0.05). If `n10` and `n01` are both small (say under ~30 combined), the test has low power and
"not significant" doesn't mean "no difference" — it means "not enough discordant examples to
tell," in which case the honest answer is "get a bigger test set" rather than "the models are
the same." A 0.5-point gap needs roughly 200+ discordant predictions to reach conventional
significance at this effect size, so with only ~40-60 discordant examples out of 2,000 you are
almost certainly underpowered.

---

### Q6. Why does logging only the final metric value (not per-step / per-example values) break reproducibility audits months later?

**Answer:** Aggregate metrics are lossy compressions of a much richer signal. If you only log
`val_accuracy: 0.884` at the end of training, you can't later: (1) run a paired significance
test against a different model (you'd need per-example correctness), (2) diagnose *when* a
metric regressed (you'd need the per-epoch curve — was it stable then dropped, or noisy
throughout?), (3) detect that the "improvement" came from an easier validation split rather
than a better model (you'd need per-example predictions to check which examples flipped).
The fix costs almost nothing at logging time — `wandb.log()` per epoch and dumping per-example
predictions as a parquet artifact — but recovering that information after the fact is usually
impossible because the exact model checkpoint and data split that produced the number are gone.

---

### Q7. Your team's MLflow tracking server has 40,000 runs across 200 experiments. Someone asks "what's our best model for churn prediction ever." What's the first thing you check, and what typically goes wrong?

**Answer:** First check: is "best" comparable across all 40,000 runs — same test set, same
metric definition, same class balance? What typically goes wrong: (1) the test set was
regenerated at some point (a data refresh, a new train/test split policy) so pre-refresh AUCs
and post-refresh AUCs are not on the same scale even though they're both logged as `roc_auc`;
(2) some runs optimized for a different metric (F1 vs AUC) and a run with slightly lower AUC
but logged as "best" by a different criterion looks anomalously good; (3) some early runs
predate a fix to a label-leakage bug, so their suspiciously-high 0.98 AUC is not real. The
practical first check is to filter by a `data_version` tag and only compare within one data
version — an experiment tracker that doesn't tag data version essentially can't answer this
question honestly across its full history.

---

### Q8. A W&B sweep found that `learning_rate=0.0031` is optimal, but when you hardcode that value and retrain from scratch, you get a noticeably worse result. What's going on?

**Answer:** Bayesian sweeps report the best trial's config, but that "best" result is itself
a noisy sample — with 50 trials each subject to random init/data-shuffling noise, the observed
best is biased upward by the same logic as taking the max of 50 noisy draws (an order-statistics
effect: `E[max of k samples] > E[single sample]` even when the underlying distributions are
identical). This is the hyperparameter-tuning analogue of multiple-comparisons inflation. The
fix is to re-run the reported-best config multiple times with different seeds and report the
*mean and spread* across those reruns, not the single lucky sweep trial's number, before trusting
it enough to hardcode into production training code.

---

### Q9. What breaks if two team members log runs to the same MLflow experiment but one of them is missing the `git commit hash` tag on half their runs?

**Answer:** Direct comparison is still possible (metrics and params are intact), but
*reproducibility and regression triage* break: if someone later notices a metric regression
between two runs and wants to bisect "which code change caused this," runs without a commit
hash can't be placed on the code timeline at all — you can't `git log` between two commits if
one side is unknown. In practice this surfaces months later as "we know run #4021 was worse than
run #4015, but we have no idea what code was different between them, and the branch it ran on
has since been deleted." The fix is to make commit-hash logging non-optional — a CI/pre-run hook
that fails the run start if `git rev-parse HEAD` can't be captured, rather than relying on
engineer discipline.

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
