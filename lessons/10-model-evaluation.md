# Lesson 10 — Model Evaluation: Metrics, Cross-Validation, Bias-Variance

## Goal
Knowing how to measure model quality is as important as training models.
Wrong metrics lead to wrong decisions. This lesson teaches you to evaluate
models correctly and avoid the most common evaluation mistakes.

## Prerequisites
Lessons 05–09

## After This Lesson You Will Be Able To
- Choose the right metric for any problem
- Implement k-fold cross-validation correctly
- Explain the bias-variance tradeoff with precision
- Avoid the most dangerous evaluation pitfalls (data leakage, test set abuse)

---

## The Most Common Evaluation Mistake

```python
# WRONG — data leakage!
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)        # fitted on ALL data

X_train, X_test = train_test_split(X_scaled, test_size=0.2)
model.fit(X_train, y_train)
model.score(X_test, y_test)               # test set was contaminated!

# RIGHT — fit scaler only on training data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # fit on train only
X_test_scaled  = scaler.transform(X_test)         # transform test with same params

model.fit(X_train_scaled, y_train)
model.score(X_test_scaled, y_test)                # clean evaluation!
```

**Data leakage:** using information from the test set during training or preprocessing.
The model appears to perform better than it actually does.
In production, performance collapses.

---

## Regression Metrics

### Mean Absolute Error (MAE)
```python
from sklearn.metrics import mean_absolute_error
mae = mean_absolute_error(y_true, y_pred)
# Average absolute error. Same units as target.
# "$15,000 average error on house prices"
# Intuitive. Robust to outliers.
```

### Root Mean Squared Error (RMSE)
```python
from sklearn.metrics import mean_squared_error
rmse = mean_squared_error(y_true, y_pred, squared=False)
# Square root of average squared error. Same units as target.
# Penalizes large errors more than MAE.
# "$22,000 RMSE on house prices" → there are some big errors
```

### R² (Coefficient of Determination)
```python
from sklearn.metrics import r2_score
r2 = r2_score(y_true, y_pred)
# Fraction of variance explained. Scale-independent.
# R²=0: model no better than predicting the mean
# R²=1: perfect predictions
# R²<0: model worse than the mean (rare, bad)
```

### Which to Use When

| Metric | Best When |
|---|---|
| MAE | You want interpretable average error in original units |
| RMSE | Large errors are disproportionately bad |
| R² | Comparing models across different datasets |
| MAPE | Percentage error matters (e.g. financial forecasting) |

---

## Classification Metrics

### Confusion Matrix — The Foundation

```
                  PREDICTED
                  Negative  Positive
ACTUAL  Negative │   TN   │   FP   │
        Positive │   FN   │   TP   │

TN = True Negative:  correctly predicted negative
FP = False Positive: predicted positive, actually negative (Type I error)
FN = False Negative: predicted negative, actually positive (Type II error)
TP = True Positive:  correctly predicted positive
```

```python
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(cm)
disp.plot()
```

### Accuracy
```
Accuracy = (TP + TN) / (TP + TN + FP + FN)

Proportion of all predictions that are correct.
MISLEADING for imbalanced classes!

95% negative class → predicting always negative = 95% accuracy (useless)
```

### Precision
```
Precision = TP / (TP + FP)

"Of everything I labeled POSITIVE, how many were actually positive?"
High precision = few false alarms.
Critical when: false positives are costly (spam filter marking valid emails as spam)
```

### Recall (Sensitivity, True Positive Rate)
```
Recall = TP / (TP + FN)

"Of all ACTUAL positives, how many did I catch?"
High recall = I catch most real positives.
Critical when: false negatives are costly (cancer screening missing real cases)
```

### F1 Score — Harmonic Mean of Precision and Recall
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)

Balances precision and recall.
Use when both matter and classes are imbalanced.
```

```python
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report

print(f"Precision: {precision_score(y_true, y_pred):.4f}")
print(f"Recall:    {recall_score(y_true, y_pred):.4f}")
print(f"F1 Score:  {f1_score(y_true, y_pred):.4f}")
print("\n", classification_report(y_true, y_pred))
```

### ROC-AUC — Threshold-Independent Metric

```python
from sklearn.metrics import roc_auc_score, roc_curve

# Uses predicted PROBABILITIES, not thresholded labels
y_proba = model.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_true, y_proba)
print(f"ROC-AUC: {auc:.4f}")
# AUC=0.5: random classifier
# AUC=1.0: perfect classifier
# AUC=0.85: "85% of the time the model ranks a random positive higher than a random negative"

# ROC Curve
fpr, tpr, thresholds = roc_curve(y_true, y_proba)
plt.plot(fpr, tpr)
plt.plot([0,1],[0,1],'k--')  # random baseline
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate (Recall)")
plt.title(f"ROC Curve (AUC={auc:.3f})")
```

### Choosing the Right Classification Metric

| Situation | Use |
|---|---|
| Balanced classes | Accuracy or F1 |
| Imbalanced classes | ROC-AUC, F1, Precision-Recall |
| False positives costly | Precision |
| False negatives costly | Recall |
| Need threshold-independent evaluation | ROC-AUC |
| Multi-class | Macro or weighted F1 |

---

## Cross-Validation — Reliable Performance Estimation

A single train/test split is noisy. The test split might be easy or hard by chance.
Cross-validation averages over multiple splits.

### K-Fold Cross-Validation

```python
from sklearn.model_selection import cross_val_score, KFold
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(n_estimators=100, random_state=42)

# 5-fold CV: split into 5 parts, test on each, train on the rest
cv = KFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=cv, scoring='roc_auc')

print(f"CV ROC-AUC scores: {scores.round(4)}")
print(f"Mean: {scores.mean():.4f} ± {scores.std():.4f}")
# "0.923 ± 0.012" is a reliable estimate of real performance
```

```
FOLD 1: train on [2,3,4,5], test on [1] → score 0.91
FOLD 2: train on [1,3,4,5], test on [2] → score 0.93
FOLD 3: train on [1,2,4,5], test on [3] → score 0.94
FOLD 4: train on [1,2,3,5], test on [4] → score 0.92
FOLD 5: train on [1,2,3,4], test on [5] → score 0.94

Average: 0.928 ± 0.013 (mean ± std)
```

### Stratified K-Fold — For Classification

Ensures each fold has the same class distribution:

```python
from sklearn.model_selection import StratifiedKFold

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=skf, scoring='f1')
# Class proportions are maintained in each fold — important for imbalanced data
```

### Nested Cross-Validation — For Hyperparameter Tuning

```python
from sklearn.model_selection import GridSearchCV, cross_val_score

# Inner CV: find best hyperparameters
inner_cv = StratifiedKFold(n_splits=3)
param_grid = {'n_estimators': [50, 100], 'max_depth': [3, 5]}
grid_search = GridSearchCV(model, param_grid, cv=inner_cv, scoring='roc_auc')

# Outer CV: estimate performance of the best model found
outer_cv = StratifiedKFold(n_splits=5)
nested_scores = cross_val_score(grid_search, X, y, cv=outer_cv, scoring='roc_auc')
print(f"Nested CV AUC: {nested_scores.mean():.4f} ± {nested_scores.std():.4f}")
```

---

## The Bias-Variance Tradeoff — Precise Understanding

```
Total Error = Bias² + Variance + Irreducible Noise

BIAS
  How much the model's average prediction differs from the true value.
  Caused by: model too simple (linear model for nonlinear data).
  Symptom: high error on TRAINING data.
  Fix: more complex model, more features.

VARIANCE
  How much predictions vary across different training sets.
  Caused by: model too complex (memorizes training noise).
  Symptom: big gap between training error and test error.
  Fix: more data, regularization, simpler model.

IRREDUCIBLE NOISE
  Inherent noise in the data that no model can explain.
  Can't be fixed — set a realistic performance ceiling.
```

```
          Error
            │
            │   bias²
            │ ──────────────────────
            │ variance      /
            │         \    /
            │          \  /
            │           \/  ← optimal
            │
            └────────────────────────→ model complexity
             simple             complex
```

### Diagnosing in Practice

```python
train_score = model.score(X_train, y_train)
test_score  = model.score(X_test, y_test)

gap = train_score - test_score

print(f"Train: {train_score:.4f}")
print(f"Test:  {test_score:.4f}")
print(f"Gap:   {gap:.4f}")

if test_score < 0.7:
    if gap < 0.05:
        print("UNDERFITTING (high bias) — model too simple")
    else:
        print("OVERFITTING (high variance) — model memorized training data")
elif gap > 0.1:
    print("OVERFITTING — consider regularization or more data")
else:
    print("GOOD FIT")
```

---

## The Test Set Is Sacred

```
RULES FOR THE TEST SET:
1. Split it off FIRST. Don't touch it until final evaluation.
2. Preprocess using statistics from TRAINING DATA ONLY.
3. Never use test performance to make model decisions.
   (If you tune on test, it becomes a validation set — get a new test set.)
4. Report test performance ONCE. The final number.

VALIDATION SET = used during development for model selection
TEST SET       = used ONCE at the end to report honest performance

If you look at test performance 20 times and pick the best model,
you've overfit to the test set. Performance in production will be worse.
```

---

## Summary

- Always split train/test before any preprocessing. Fit preprocessing on train only.
- Regression metrics: MAE (interpretable), RMSE (penalizes large errors), R² (explained variance)
- Classification: don't use accuracy for imbalanced data — use F1, ROC-AUC instead
- Cross-validation gives reliable estimates with uncertainty (mean ± std)
- Bias = model too simple, Variance = model too complex
- The test set is used ONCE, at the very end. Never tune on it.

---

## Check Your Understanding — Q&A

### Q1. A cancer screening model has recall=0.98 but precision=0.15. Is this acceptable?

**Answer:** Likely yes for initial screening. Recall=0.98 means we catch 98% of actual
cancers (very few missed = low false negatives). Precision=0.15 means 85% of positive
predictions are false alarms — but these get further tested and ruled out. In cancer
screening, missing a real cancer (false negative) is catastrophically worse than an
unnecessary follow-up test (false positive). The design is intentional. If precision
needs improvement, add a second more precise screening stage.

---

### Q2. Why should you use StratifiedKFold instead of regular KFold for classification?

**Answer:** With regular KFold, some folds might have very different class proportions by
chance — especially on imbalanced data. A fold with 99% class 0 gives a very different
score than one with 85% class 0. StratifiedKFold ensures each fold reflects the same class
proportions as the full dataset, making fold scores comparable and their mean a reliable
estimate of true out-of-sample performance.

---

### Q3. Your model has 99% accuracy but ROC-AUC of 0.51. What happened?

**Answer:** Severe class imbalance. The model learned to predict the dominant class (say 99%
negative) almost always. Accuracy is 99% because the dominant class is 99%. But ROC-AUC
≈ 0.51 means the model barely does better than random at ranking positives above negatives.
The model has learned nothing useful about the positive class. Use class_weight='balanced',
collect more positive examples, or use SMOTE to oversample.

---

### Q4. You perform 5-fold cross-validation and get scores [0.85, 0.91, 0.79, 0.90, 0.87]. What do you report?

**Answer:** Mean ± Standard Deviation: 0.864 ± 0.044. The standard deviation tells you
how much performance varies across folds — high std means performance is sensitive to
which data is in the training set (high variance). You would report "AUC: 0.864 ± 0.044"
and also note the fold range (0.79–0.91). The fold with AUC=0.79 warrants investigation —
is there something unusual about that test fold's data?

---

## Hands-On Practice Tasks

### Task 1 — The Imbalanced Data Trap

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score,
                              classification_report, confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Create SEVERELY imbalanced dataset: 98% class 0, 2% class 1
X, y = make_classification(n_samples=5000, n_features=20, n_informative=10,
                            weights=[0.98, 0.02], random_state=42)

print(f"Class 0: {np.sum(y==0)} ({np.mean(y==0):.1%})")
print(f"Class 1: {np.sum(y==1)} ({np.mean(y==1):.1%})")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# Baseline: always predict majority class
majority_pred = np.zeros(len(y_test), dtype=int)
print(f"\nBaseline (always 0):")
print(f"  Accuracy: {accuracy_score(y_test, majority_pred):.4f}")
print(f"  AUC:      {roc_auc_score(y_test, majority_pred):.4f}")
print(f"  F1:       {f1_score(y_test, majority_pred):.4f}")

# Model 1: regular logistic regression
lr = LogisticRegression(max_iter=500, random_state=42)
lr.fit(X_train_s, y_train)
lr_pred = lr.predict(X_test_s)
lr_proba = lr.predict_proba(X_test_s)[:, 1]
print(f"\nLogistic Regression (no class weight):")
print(f"  Accuracy: {accuracy_score(y_test, lr_pred):.4f}")
print(f"  AUC:      {roc_auc_score(y_test, lr_proba):.4f}")
print(f"  F1:       {f1_score(y_test, lr_pred):.4f}")
print(classification_report(y_test, lr_pred))

# Model 2: balanced logistic regression
lr_bal = LogisticRegression(class_weight='balanced', max_iter=500, random_state=42)
lr_bal.fit(X_train_s, y_train)
lr_bal_pred = lr_bal.predict(X_test_s)
lr_bal_proba = lr_bal.predict_proba(X_test_s)[:, 1]
print(f"Logistic Regression (class_weight='balanced'):")
print(f"  Accuracy: {accuracy_score(y_test, lr_bal_pred):.4f}")  # lower!
print(f"  AUC:      {roc_auc_score(y_test, lr_bal_proba):.4f}")  # similar or better
print(f"  F1:       {f1_score(y_test, lr_bal_pred):.4f}")          # much better!
print(classification_report(y_test, lr_bal_pred))

# LESSON: balanced model has LOWER accuracy but HIGHER F1 and catches more minority class
# Use AUC and F1 for imbalanced data, not accuracy
```

---

### Task 2 — Build a Complete Evaluation Report

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (roc_curve, precision_recall_curve, auc,
                              confusion_matrix, ConfusionMatrixDisplay)
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler

X, y = make_classification(n_samples=2000, n_features=15, weights=[0.7, 0.3], random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y)

scaler = StandardScaler()
X_train_s, X_test_s = scaler.fit_transform(X_train), scaler.transform(X_test)

model = GradientBoostingClassifier(n_estimators=100, random_state=42)
model.fit(X_train_s, y_train)
y_proba = model.predict_proba(X_test_s)[:, 1]
y_pred  = model.predict(X_test_s)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# 1. ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)
axes[0].plot(fpr, tpr, lw=2, label=f'AUC = {roc_auc:.3f}')
axes[0].plot([0,1],[0,1],'k--')
axes[0].set_xlabel('FPR'); axes[0].set_ylabel('TPR')
axes[0].set_title('ROC Curve'); axes[0].legend()

# 2. Precision-Recall Curve
precision, recall, _ = precision_recall_curve(y_test, y_proba)
pr_auc = auc(recall, precision)
axes[1].plot(recall, precision, lw=2, label=f'PR-AUC = {pr_auc:.3f}')
axes[1].axhline(y_test.mean(), color='r', linestyle='--', label=f'Baseline = {y_test.mean():.3f}')
axes[1].set_xlabel('Recall'); axes[1].set_ylabel('Precision')
axes[1].set_title('Precision-Recall Curve'); axes[1].legend()

# 3. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm).plot(ax=axes[2])
axes[2].set_title('Confusion Matrix')

plt.tight_layout()
plt.savefig('evaluation_report.png', dpi=100, bbox_inches='tight')

# Cross-validation
skf = StratifiedKFold(5, shuffle=True, random_state=42)
cv_auc = cross_val_score(GradientBoostingClassifier(n_estimators=100, random_state=42),
                          X_train_s, y_train, cv=skf, scoring='roc_auc')
print(f"CV AUC: {cv_auc.mean():.4f} ± {cv_auc.std():.4f}")
print(f"Test AUC: {roc_auc:.4f}")
```

---

## What Top 1% Engineers Know

**1. PR-AUC is better than ROC-AUC for imbalanced data.**
ROC-AUC can look great even when the model barely catches the minority class. Precision-Recall
AUC measures performance specifically on positive class prediction, making it more informative
when positives are rare (fraud, medical conditions, rare events).

**2. Choose your operating threshold based on business cost, not 0.5.**
The default threshold of 0.5 is almost never optimal. For fraud detection: false negatives
(missed fraud) might cost $10,000 each, false positives cost $10 (declining a card). The
optimal threshold maximizes: 10000*FN + 10*FP minimized. Use precision-recall curves to
pick the right threshold for your business cost tradeoff.
