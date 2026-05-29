# Lesson 08 — Gradient Boosting & XGBoost

## Goal
Understand gradient boosting — the algorithm behind the majority of winning
solutions on structured/tabular data. XGBoost, LightGBM, and CatBoost all
implement this idea.

## Prerequisites
Lesson 07 — Decision Trees & Random Forests

## After This Lesson You Will Be Able To
- Explain boosting vs bagging at the algorithmic level
- Train an XGBoost model and tune the critical hyperparameters
- Understand why gradient boosting often outperforms random forests
- Know when to use XGBoost vs LightGBM vs CatBoost

---

## Bagging vs Boosting — The Core Difference

```
BAGGING (Random Forest)
  Build many trees IN PARALLEL on different data samples.
  Each tree is independent.
  Combine by averaging/voting.
  Goal: reduce variance.

BOOSTING
  Build trees SEQUENTIALLY.
  Each tree CORRECTS the errors of the previous trees.
  Combine by weighted sum.
  Goal: reduce bias.
```

Boosting is like a team where each new member focuses on the problems the
previous members got wrong.

---

## Gradient Boosting — The Algorithm

### Step-by-Step

```
1. Start with a simple prediction: ŷ₀ = mean(y)

2. Compute residuals: r₁ = y - ŷ₀
   (these are the errors — what the current model gets wrong)

3. Fit a shallow tree to the RESIDUALS (not the original target!)
   tree₁ learns to predict the errors

4. Update: ŷ₁ = ŷ₀ + lr × tree₁(x)
   (add a small correction in the right direction)

5. Compute new residuals: r₂ = y - ŷ₁
6. Fit tree₂ to r₂
7. Update: ŷ₂ = ŷ₁ + lr × tree₂(x)
8. Repeat for T trees
```

Each tree is correcting what all previous trees got wrong.
The learning rate `lr` controls how aggressively to correct.

### A Concrete Example

```
House true price: $400,000

Round 0: Predict mean = $350,000
         Residual = 400 - 350 = $50,000

Round 1: Tree 1 predicts residual $45,000
         New prediction: 350 + 0.1 × 45 = $354,500
         Residual = 400 - 354.5 = $45,500

Round 2: Tree 2 predicts residual $41,000
         New prediction: 354.5 + 0.1 × 41 = $358,600
         Residual = $41,400

...after 300 rounds: prediction ≈ $399,500 (very close!)
```

### Why "Gradient" Boosting?

The residuals `y - ŷ` are actually the **negative gradient of MSE loss**:
```
∂MSE/∂ŷ = -(y - ŷ)

So residuals = negative gradient direction.
Fitting a tree to residuals = gradient descent in function space.
This works for ANY differentiable loss — that's the "gradient" part.
```

---

## XGBoost in Practice

```python
import xgboost as xgb
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.datasets import make_regression
from sklearn.metrics import mean_squared_error
import numpy as np

X, y = make_regression(n_samples=5000, n_features=20, noise=20, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = xgb.XGBRegressor(
    n_estimators=300,        # number of trees
    max_depth=6,             # depth of each tree
    learning_rate=0.1,       # shrinkage rate
    subsample=0.8,           # fraction of samples per tree (like bagging)
    colsample_bytree=0.8,    # fraction of features per tree (like RF)
    reg_alpha=0.1,           # L1 regularization on weights
    reg_lambda=1.0,          # L2 regularization on weights
    n_jobs=-1,
    random_state=42
)

model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    early_stopping_rounds=20,   # stop if val loss doesn't improve for 20 rounds
    verbose=False
)

y_pred = model.predict(X_test)
rmse = mean_squared_error(y_test, y_pred, squared=False)
print(f"RMSE: {rmse:.3f}")
print(f"Best iteration: {model.best_iteration}")
```

### Early Stopping — Critical for Preventing Overfitting

```python
model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    early_stopping_rounds=50,
    verbose=10   # print every 10 rounds
)

# XGBoost stops training when validation loss hasn't improved for 50 rounds.
# Uses the best model automatically.
# This removes the need to hand-tune n_estimators.
```

---

## The Key Hyperparameters Explained

```
n_estimators (100–2000)
  Number of trees. More trees = better (with early stopping to prevent overfit).
  With early stopping: set high (1000+) and let XGBoost decide when to stop.

learning_rate (0.01–0.3)
  Step size at each boosting round.
  Lower lr = more trees needed, but often better generalization.
  Low lr (0.01) + many trees (1000) often beats high lr (0.1) + few trees (100).
  Rule: lower lr → increase n_estimators proportionally.

max_depth (3–10)
  Depth of each individual tree.
  Deeper trees = more complex patterns, more overfit risk.
  Default 6 is usually fine. Try 3-8.

subsample (0.5–1.0)
  Fraction of training samples used per tree (like bagging).
  Lower = more regularization. Default 1.0. Try 0.8.

colsample_bytree (0.5–1.0)
  Fraction of features used per tree.
  Lower = more regularization. Default 1.0. Try 0.8.

min_child_weight (1–10)
  Minimum sum of instance weights in a child node.
  Higher = more regularization. Controls overfitting on rare classes/values.

reg_alpha (L1), reg_lambda (L2)
  L1/L2 regularization on leaf weights.
  Helps prevent overfitting, especially with many features.
```

### Hyperparameter Tuning Strategy

```python
from sklearn.model_selection import RandomizedSearchCV

param_grid = {
    'n_estimators': [200, 500, 1000],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.05, 0.1],
    'subsample': [0.7, 0.8, 0.9],
    'colsample_bytree': [0.7, 0.8, 0.9],
    'min_child_weight': [1, 3, 5],
}

search = RandomizedSearchCV(
    xgb.XGBRegressor(n_jobs=-1),
    param_grid,
    n_iter=50,          # try 50 random combinations
    cv=5,               # 5-fold cross-validation
    scoring='neg_root_mean_squared_error',
    n_jobs=-1,
    random_state=42
)
search.fit(X_train, y_train)
print(search.best_params_)
```

---

## XGBoost vs LightGBM vs CatBoost

All three implement gradient boosting. The differences:

| | XGBoost | LightGBM | CatBoost |
|---|---|---|---|
| Speed | Medium | Fast | Medium |
| Memory | Medium | Low | Medium |
| Categorical features | Manual encoding needed | `categorical_feature` param | Native, no encoding |
| Best for | General use | Large datasets | Datasets with many categoricals |
| GPU support | ✅ | ✅ | ✅ |
| Popularity | Most common | Fastest | Best for categoricals |

```python
# LightGBM — faster, lower memory, works well on large datasets
import lightgbm as lgb

lgb_model = lgb.LGBMRegressor(
    n_estimators=1000,
    learning_rate=0.05,
    num_leaves=63,        # controls complexity instead of max_depth
    n_jobs=-1
)
lgb_model.fit(X_train, y_train,
              eval_set=[(X_test, y_test)],
              callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)])
```

---

## Feature Importance in Gradient Boosting

```python
import pandas as pd
import matplotlib.pyplot as plt

# Three types of importance:
# 'weight'   — how many times a feature is used for splitting
# 'gain'     — average gain when feature is used for splitting (most informative)
# 'cover'    — how many samples a feature covers when used for splitting

importance_gain = model.get_booster().get_score(importance_type='gain')
importance_series = pd.Series(importance_gain).sort_values(ascending=False)
importance_series.head(15).plot.bar(figsize=(12, 4))
plt.title("Feature Importance (Gain)")
plt.tight_layout()
```

---

## When Gradient Boosting Beats Random Forests

```
Gradient Boosting wins when:
  - You can spend time tuning hyperparameters
  - Training time is acceptable
  - Dataset has many informative features
  - Ensemble of corrections is better than ensemble of independent models

Random Forest wins when:
  - You want a strong out-of-the-box model (less tuning)
  - Faster training time matters
  - Dataset is smaller
  - You want OOB score for free validation
```

**Practical tip:** XGBoost/LightGBM is almost always worth trying for tabular data.
It wins more Kaggle competitions than any other algorithm family for structured data.

---

## Summary

- Boosting: sequential trees, each correcting previous errors
- Gradient boosting: fit each tree to the gradient (residuals) of the loss
- XGBoost: leading implementation with regularization and GPU support
- Key hyperparameters: n_estimators, max_depth, learning_rate, subsample
- Early stopping: essential — automatically prevents overfitting on trees
- LightGBM for speed, CatBoost for categorical-heavy data

---

## Check Your Understanding — Q&A

### Q1. Why does a lower learning rate in XGBoost usually improve generalization?

**Answer:** Lower learning rate makes smaller corrections at each step — the model
learns more gradually, requiring more trees but being less likely to overfit to any
single data pattern. Analogous to taking smaller gradient descent steps: you're less
likely to overshoot and more likely to find a smooth minimum. With early stopping,
the model automatically uses as many trees as needed, so there's little downside to
using a small learning rate.

---

### Q2. If your XGBoost model overfits (train RMSE 1.2, test RMSE 3.8), which hyperparameters would you tune first?

**Answer:** In order: (1) Lower `max_depth` (3-4 instead of 6+) — the most effective
regularization. (2) Lower `subsample` and `colsample_bytree` to 0.7-0.8. (3) Increase
`min_child_weight` to 3-5. (4) Add L1/L2 regularization via `reg_alpha`/`reg_lambda`.
(5) Lower `learning_rate` and increase `n_estimators`. These reduce the model's
ability to memorize training data noise.

---

### Q3. Why does early stopping use a separate validation set, not the training set?

**Answer:** The training loss always decreases as you add more trees — by definition,
each new tree is fitted to reduce training residuals. You can't use training loss to
decide when to stop; it never goes up. Validation loss reflects generalization — it
decreases initially then increases when the model starts overfitting. Early stopping
monitors validation loss and stops when it stops improving, finding the generalization-optimal
number of trees.

---

### Q4. What is the difference between the 'gain' and 'weight' feature importance in XGBoost?

**Answer:** 'Weight' counts how many times a feature appears as a split point across all trees —
biased toward features with many possible split values (high cardinality features).
'Gain' measures the average improvement in loss each time a feature is used for splitting —
more meaningful, reflects actual contribution to accuracy. Always prefer 'gain' for
understanding which features are most impactful. Permutation importance (shuffle feature,
measure accuracy drop) is another unbiased alternative.

---

## Hands-On Practice Tasks

### Task 1 — XGBoost on Real Tabular Data (Pima Diabetes)

```python
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score, classification_report
import matplotlib.pyplot as plt

# Load Pima Indians Diabetes dataset
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
cols = ['pregnancies','glucose','blood_pressure','skin_thickness','insulin','bmi','pedigree','age','outcome']
df = pd.read_csv(url, names=cols)

print(df.describe())
print(f"\nClass balance: {df['outcome'].value_counts(normalize=True).round(3).to_dict()}")

X = df.drop('outcome', axis=1)
y = df['outcome']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# XGBoost with early stopping
model = xgb.XGBClassifier(
    n_estimators=500,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=3,
    use_label_encoder=False,
    eval_metric='auc',
    n_jobs=-1,
    random_state=42
)

model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    early_stopping_rounds=30,
    verbose=50
)

y_proba = model.predict_proba(X_test)[:, 1]
y_pred  = model.predict(X_test)

print(f"\nTest AUC: {roc_auc_score(y_test, y_proba):.4f}")
print(f"Stopped at round: {model.best_iteration}")
print(classification_report(y_test, y_pred))

# Feature importance
xgb.plot_importance(model, importance_type='gain', max_num_features=8)
plt.tight_layout()
plt.savefig('xgb_importance.png', dpi=100, bbox_inches='tight')

# CHALLENGE: try learning_rate=0.3 vs 0.01. How does it change best_iteration?
# CHALLENGE: try max_depth=2 vs 10. What do you see in train vs test AUC?
```

---

### Task 2 — Compare XGBoost vs LightGBM on a Large Dataset

```python
import time
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import xgboost as xgb
import lightgbm as lgb

# Large dataset to see speed difference
X, y = make_classification(n_samples=100000, n_features=50, n_informative=20, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

results = {}

# XGBoost
start = time.time()
xgb_model = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                                 eval_metric='auc', n_jobs=-1, random_state=42)
xgb_model.fit(X_train, y_train, eval_set=[(X_test, y_test)],
               early_stopping_rounds=20, verbose=False)
results['XGBoost'] = {'time': time.time()-start, 'auc': roc_auc_score(y_test, xgb_model.predict_proba(X_test)[:,1])}

# LightGBM
start = time.time()
lgb_model = lgb.LGBMClassifier(n_estimators=500, num_leaves=63, learning_rate=0.05,
                                  n_jobs=-1, random_state=42, verbose=-1)
lgb_model.fit(X_train, y_train,
               eval_set=[(X_test, y_test)],
               callbacks=[lgb.early_stopping(20), lgb.log_evaluation(-1)])
results['LightGBM'] = {'time': time.time()-start, 'auc': roc_auc_score(y_test, lgb_model.predict_proba(X_test)[:,1])}

for name, r in results.items():
    print(f"{name}: AUC={r['auc']:.4f}, Time={r['time']:.1f}s")

# LightGBM is typically 3-5x faster with similar AUC
```

---

## What Top 1% Engineers Know

**1. Always use early stopping — it removes n_estimators from your tuning list.**
Set n_estimators=2000 (or more), use eval_set + early_stopping_rounds=50. XGBoost finds the
optimal number of trees automatically. Without early stopping, you're guessing at n_estimators.

**2. Gradient boosting is sensitive to data quality in a way random forests are not.**
Outliers, mislabeled examples, and noisy features hurt gradient boosting more than random forests.
Always do EDA and data cleaning before gradient boosting. Garbage in → garbage out, more so here.

**3. Learning rate + n_estimators are coupled. More trees → lower lr needed.**
If you lower lr from 0.1 to 0.01, increase n_estimators by 10× (and rely on early stopping
to find the right amount). Low lr + many trees is almost always better than high lr + few trees.
