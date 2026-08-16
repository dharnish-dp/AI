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

### Hand-Computed Example — Full Confusion Matrix Arithmetic

100 patients screened for a disease that truly affects 20 of them (20% prevalence).
The model flags 25 as positive; of those 25 flagged, 18 are truly diseased.

```
Ground truth: 20 diseased, 80 healthy
Model flags 25 positive, 75 negative
Of the 25 flagged positive: 18 are truly diseased (TP), so 25-18=7 are healthy (FP)
Of the 20 truly diseased: 18 were caught (TP), so 20-18=2 were missed (FN)
Of the 80 truly healthy: 7 were wrongly flagged (FP), so 80-7=73 correctly cleared (TN)

Confusion matrix:
                Predicted Neg   Predicted Pos
Actual Neg           73 (TN)         7 (FP)
Actual Pos            2 (FN)        18 (TP)

Sanity check: TN+FP+FN+TP = 73+7+2+18 = 100 ✓ (all patients accounted for)

Accuracy  = (TP+TN)/(total) = (18+73)/100 = 91/100 = 0.91
Precision = TP/(TP+FP) = 18/(18+7) = 18/25 = 0.72
Recall    = TP/(TP+FN) = 18/(18+2) = 18/20 = 0.90
F1        = 2*(Precision*Recall)/(Precision+Recall)
          = 2*(0.72*0.90)/(0.72+0.90) = 2*0.648/1.62 = 1.296/1.62 = 0.80
```

Notice accuracy (0.91) looks great but hides that 2 of 20 sick patients were missed
(10% miss rate) and nearly a third of positive flags were false alarms (28% of
flagged patients were actually healthy) — exactly why a single scalar metric,
whichever one you pick, only tells part of the story; always report the full
confusion matrix or at minimum precision AND recall together.

### Degenerate Case — Precision Undefined (0/0) When the Model Predicts Zero Positives

Extend the disease-screening example to a badly miscalibrated model that, at its
default threshold, is so conservative it flags NO ONE as positive (TP=0, FP=0):

```
Confusion matrix:
                Predicted Neg   Predicted Pos
Actual Neg            80 (TN)        0 (FP)
Actual Pos            20 (FN)        0 (TP)

Accuracy  = (0+80)/100 = 0.80   ← looks "fine" at a glance!
Precision = TP/(TP+FP) = 0/(0+0) = 0/0 → UNDEFINED (division by zero)
Recall    = TP/(TP+FN) = 0/(0+20) = 0.0
F1        = 2*(undefined * 0.0)/(undefined + 0.0) → UNDEFINED
```

A naive from-scratch implementation of precision will raise `ZeroDivisionError` or
silently produce `NaN` here. sklearn's convention (and the mathematically
defensible one) is to define precision as 0.0 in this case with a
`UndefinedMetricWarning`, on the reasoning that "the model made zero positive
predictions, so among the (zero) things it called positive, the fraction correct
is trivially reported as 0 rather than left undefined" — but this is a convention,
not a derivable fact, and different libraries handle it differently (some raise,
some warn-and-return-0, some return NaN). The production lesson: NEVER just call
`f1_score()` and trust the number blindly on a very conservative or very
aggressive model — always also check `(y_pred==1).sum()` (how many positives the
model actually predicted) before trusting precision/F1, because a suspiciously
high precision score can be a `0/0→0` or a `1/1` artifact from a model predicting
almost nothing, not genuine skill.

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

### Deriving Why AUC = "Probability a Random Positive Outranks a Random Negative"

The claim in the code comment above ("AUC=0.85 means 85% of the time the model
ranks a random positive higher than a random negative") isn't just a convenient
restatement — it's a theorem (the Mann-Whitney U statistic equivalence), and it's
provable directly from the ROC curve's construction.

**Setup.** The ROC curve plots TPR (y-axis) against FPR (x-axis) as the decision
threshold t sweeps from 1 down to 0. At threshold t, `TPR(t) = P(ŷ > t | y=1)` and
`FPR(t) = P(ŷ > t | y=0)`. AUC is the area under this curve:
`AUC = ∫₀¹ TPR(FPR⁻¹(x)) dx`, which by a change of variables (integrating over t
instead of FPR directly, using `dx = FPR'(t)dt`) becomes:

```
AUC = ∫ TPR(t) · (-FPR'(t)) dt   over t from 1 to 0 (flipping sign for direction)
    = -∫ P(ŷ>t | y=1) · d/dt[P(ŷ>t | y=0)] dt
```

**Step — recognize this integral as an expectation.** `-FPR'(t)dt` is exactly the
probability density of a random negative example's score falling at exactly t
(since FPR(t) is P(score>t) for negatives, its negative derivative is the density
of the negative-class score distribution). So the integral says: "for a randomly
drawn negative example with score exactly t, what's the probability a randomly
drawn positive example scores higher than t?" — integrated (averaged) over every
possible t weighted by how likely a negative example is to land there. That is
*precisely* the definition of `P(score_positive > score_negative)` for a randomly
drawn positive/negative pair. Formally:

```
AUC = P(ŷ_pos > ŷ_neg)   for a randomly drawn positive example and negative example
```

(with ties handled as 0.5 credit in the discrete/finite-sample version, which is
what `roc_auc_score` computes via the Mann-Whitney U statistic under the hood —
this is why `roc_auc_score` and the Mann-Whitney U test are mathematically the
same computation, just packaged for different purposes.)

### Hand-Computed Example — Verify the AUC = Ranking-Probability Claim

3 positive examples (scores 0.9, 0.6, 0.3) and 2 negative examples (scores 0.7,
0.2). Compute AUC two ways and confirm they match.

```
METHOD 1 — count all positive/negative pairs, score 1 if positive > negative,
0.5 if tied, 0 if negative > positive:

Pairs (pos, neg):
  (0.9, 0.7): 0.9 > 0.7 → 1
  (0.9, 0.2): 0.9 > 0.2 → 1
  (0.6, 0.7): 0.6 < 0.7 → 0
  (0.6, 0.2): 0.6 > 0.2 → 1
  (0.3, 0.7): 0.3 < 0.7 → 0
  (0.3, 0.2): 0.3 > 0.2 → 1

Total pairs = 3*2 = 6.  Sum of scores = 1+1+0+1+0+1 = 4
AUC (Method 1) = 4/6 = 0.667

METHOD 2 — trace the ROC curve directly. Sort all 5 scores descending with labels:
  0.9(P), 0.7(N), 0.6(P), 0.3(P), 0.2(N)

Sweep threshold from high to low, plotting (FPR, TPR) after each point:
  Start: (FPR=0, TPR=0)
  After 0.9(P): TP=1/3 → TPR=0.333, FP=0/2 → FPR=0.0   point (0.0, 0.333)
  After 0.7(N): TP=1/3, FP=1/2 → FPR=0.5                 point (0.5, 0.333)
  After 0.6(P): TP=2/3=0.667, FP=1/2=0.5                 point (0.5, 0.667)
  After 0.3(P): TP=3/3=1.0,   FP=1/2=0.5                 point (0.5, 1.0)
  After 0.2(N): TP=3/3=1.0,   FP=2/2=1.0                 point (1.0, 1.0)

Area under this step curve (trapezoids between consecutive points):
  (0,0.333)→(0.5,0.333): width=0.5, height=0.333 → rectangle area = 0.5*0.333=0.1665
  (0.5,0.333)→(0.5,0.667): width=0 (vertical jump) → area=0
  (0.5,0.667)→(0.5,1.0): width=0 → area=0
  (0.5,1.0)→(1.0,1.0): width=0.5, height=1.0 → area=0.5*1.0=0.5

Total AUC (Method 2) = 0.1665 + 0.5 = 0.667
```

Both methods give **exactly 0.667** — confirming the theorem, not just illustrating
it. This also shows precisely why AUC is threshold-independent: it's computed by
sweeping over ALL thresholds and integrating, never committing to one.

### Deriving the Bias-Variance Decomposition (Not Just Stating It)

`Total Error = Bias² + Variance + Irreducible Noise` is asserted in most courses.
Derive it from the definition of expected squared error, no steps skipped.

**Setup.** Assume the true relationship is `y = f(x) + ε`, where `ε` is
zero-mean noise (`E[ε]=0`) with variance `σ²`, independent of x. Let `f̂(x)` be a
model trained on a random training set (so `f̂` itself is a random variable —
different training sets produce different fitted functions). We want
`E[(y - f̂(x))²]`, the expected squared error at a fixed test point x, averaged
over both the noise ε and the randomness of which training set produced f̂.

**Step 1 — substitute y = f(x) + ε and expand the square.**

```
E[(y-f̂)²] = E[(f(x) + ε - f̂)²]
```

Add and subtract `E[f̂]` (the average prediction across all possible training
sets) inside the parenthesis — a standard "add zero" trick:

```
= E[( (f(x) - E[f̂]) + (E[f̂] - f̂) + ε )²]
```

**Step 2 — expand the square of a three-term sum.** For terms A, B, C:
`(A+B+C)² = A² + B² + C² + 2AB + 2AC + 2BC`. Here `A = f(x)-E[f̂]` (a constant, not
random — call it "Bias"), `B = E[f̂]-f̂` (random, depends on training set), `C = ε`
(random noise, independent of everything else).

```
E[(A+B+C)²] = A² + E[B²] + E[C²] + 2A·E[B] + 2A·E[C] + 2E[BC]
```

**Step 3 — kill the cross terms one at a time.**
- `E[B] = E[E[f̂]-f̂] = E[f̂] - E[f̂] = 0` (by definition of E[f̂]), so `2A·E[B]=0`.
- `E[C] = E[ε] = 0` (given), so `2A·E[C]=0`.
- `E[BC] = E[B]·E[C] = 0·0 = 0` (B and C are independent — the noise ε is
  independent of which training set was drawn — so the expectation of the product
  factors into the product of expectations).

**Step 4 — what remains.**

```
E[(y-f̂)²] = A² + E[B²] + E[C²]
          = (f(x)-E[f̂])²  +  E[(f̂-E[f̂])²]  +  E[ε²]
          =    Bias²      +      Variance    +   σ²  (irreducible noise)
```

Every term now has a name matching its formula exactly: `Bias = f(x)-E[f̂]` (how far
the model's AVERAGE prediction is from truth), `Variance = E[(f̂-E[f̂])²]` (exactly
the statistical definition of variance — how much f̂ fluctuates around its own
mean across different training sets), and `E[ε²]=σ²` (the noise variance, present
regardless of model choice). This decomposition is exact, not approximate — no
terms were dropped, only cross-terms that provably equal zero under the stated
independence assumptions.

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

## Failure Modes & Production War Stories

**1. A model reported CV AUC of 0.94 but production AUC of 0.71 within the first
week, traced to target leakage through a feature computed AFTER the prediction
point in time.** The feature `days_since_last_support_ticket` was computed using
the ENTIRE customer history at the time the training dataset was built (including
tickets filed after the churn event being predicted) — for churned customers, a
support ticket often gets filed as part of the cancellation process itself, so
this feature leaked a near-perfect signal that would never be available at actual
prediction time (before churn happens). Diagnosed by checking feature importance
(this feature dominated at >0.4 importance) combined with manually tracing one
row's feature-computation timestamp against its label-event timestamp — the
feature's data was pulled 2 weeks AFTER the labeled churn date for several rows.
Fix: rebuilt the feature pipeline with strict point-in-time correctness (only use
data available strictly before the prediction cutoff for every row), which is
the single most common real-world cause of "great offline metrics, terrible
production performance."

**2. Nested cross-validation reported AUC 0.88 ± 0.03, but a single 80/20 train-
test split reported 0.95 — the team almost shipped based on the optimistic single-
split number before someone insisted on cross-validation.** Root cause: a single
random split can, by chance, place an unusually "easy" subset of data in the test
fold — the 0.95 split happened to have a test set that under-represented a hard
subpopulation (customers in a specific low-activity segment that the model
consistently struggled with). Diagnosed by looking at the per-fold AUC breakdown
from the 5-fold CV (`[0.91, 0.90, 0.87, 0.84, 0.88]`) and noticing folds 3-4 were
substantially worse — investigating those specific fold's held-out rows revealed
the hard subpopulation. Fix: always report CV mean±std, not a single split; a std
of 0.03-0.05 across folds like this is a meaningful signal of real performance
variability that a single lucky/unlucky split would have hidden entirely.

**3. `StandardScaler().fit_transform()` was called once on the full dataset before
`train_test_split`, inflating validation accuracy by roughly 3 percentage points
compared to a corrected pipeline — small but real leakage that compounded across
dozens of models trained the same buggy way.** Even though scaling is a "simple"
transform, fitting it on the full dataset lets the mean/std used to scale test
rows be influenced by the test rows themselves — a small amount of information
about the test distribution (its mean and variance) leaks into every training
row's scaled representation via the shared scaler parameters. Diagnosed by
re-running the exact same experiment with `Pipeline([('scaler', StandardScaler()),
('model', ...)])` fit only inside each CV fold — mean CV accuracy dropped from
0.887 to 0.859, a small but consistent 2.8-point drop, replicated across 12
different model configurations that had all been evaluated with the leaky
preprocessing. Fix: ALWAYS wrap preprocessing + model in a single `Pipeline` and
pass the pipeline (not the pre-scaled data) to `cross_val_score` — this guarantees
the scaler is refit independently inside each fold, exactly as it would be at
actual deployment time.

**4. A fraud model's threshold was tuned to maximize F1 on a validation set with
0.5% fraud rate, then deployed to production where the fraud rate had drifted to
2.1% (four months later, after a targeted attack campaign) — the "optimal"
threshold became badly miscalibrated.** F1 (and precision/recall generally) are
sensitive to the actual class balance at evaluation time, and a threshold chosen
to balance precision/recall at one base rate does NOT automatically transfer to a
different base rate — as fraud prevalence rose 4×, the same threshold produced a
precision that dropped from 0.61 to 0.31 (more false positives relative to true
positives, because more of the "medium-confidence" flagged transactions were now
actually fraud that the threshold was calibrated to treat as noise). Diagnosed by
plotting the model's predicted-probability distribution over time and noticing
the proportion of high-confidence predictions rising steadily, then confirming
against ground-truth fraud rate from confirmed chargebacks. Fix: monitor the
actual positive rate in production continuously and recalibrate/re-threshold
(or better, retrain) on a cadence tied to detected drift, not a fixed annual
schedule.

**5. Two data scientists reported different "test AUC" for what they believed was
the same experiment, off by 0.06, traced to one of them accidentally re-using the
test set as part of hyperparameter search (GridSearchCV scoring against the held-
out test split instead of a proper validation split).** Because `GridSearchCV`
internally cross-validates and picks the best hyperparameters based on whatever
data it's given, running it directly on what was labeled "test data" silently
converts that data into a validation set — the reported "test" score after
selecting the best hyperparameters is now optimistic (the hyperparameters were
chosen, in part, to do well on exactly that data). Diagnosed by tracing the code:
one script called `grid_search.fit(X_test, y_test)` by a copy-paste variable-
naming mistake, then reported `grid_search.best_score_` as "the test score."
Fix: rigorously separate three data roles (train / validation-for-tuning / test-
for-final-report-only) with distinct variable names enforced by convention or
even directory structure, and treat any hyperparameter search touching the
"test" variable as an automatic code-review red flag.

---

## Interview-Level Drills

**Q1. Derive why accuracy is a special case of a weighted combination of TPR and
TNR (specificity), and use that to explain exactly why it fails under imbalance.**

**Answer:** `Accuracy = (TP+TN)/n`. Writing `n = n_pos + n_neg` and dividing TP by
n_pos (giving TPR=Recall) and TN by n_neg (giving TNR=Specificity):
`Accuracy = (n_pos·TPR + n_neg·TNR)/n = (n_pos/n)·TPR + (n_neg/n)·TNR`. This shows
accuracy is exactly a prevalence-WEIGHTED average of TPR and TNR, weighted by each
class's share of the data. Under severe imbalance (say n_neg/n = 0.99), accuracy
becomes `≈ 0.99·TNR + 0.01·TPR` — it is almost entirely determined by how well the
model does on the MAJORITY class, and a model that scores TPR=0 (catches zero
positives) but TNR=1 still achieves accuracy≈0.99. This isn't a vague "accuracy is
misleading" claim — it's an exact algebraic consequence of the weights n_pos/n and
n_neg/n in the formula above.

**Q2. Why does the bias-variance decomposition derived above require the
assumption that noise ε is independent of the training-set randomness (the B, C
independence used to zero out `E[BC]`)? What real-world scenario violates this?**

**Answer:** The derivation used `E[BC] = E[B]E[C]` specifically because B (which
training set you happened to draw) and C (the noise on the CURRENT test point) were
assumed independent. This assumption breaks if the same noise process that
corrupts the test label also influenced which training examples were available —
for example, in an active-learning or feedback-loop system where a model's own
past predictions influence which examples get labeled and included in future
training data, the "noise" in a label and the composition of the training set can
become correlated (a systematic labeling bias that affects both). When that
happens, the clean three-term decomposition picks up nonzero cross-terms, and the
observed error can no longer be cleanly attributed to bias vs variance vs
irreducible noise — this is one of the theoretical reasons feedback loops in ML
systems (recommender systems, fraud models trained on their own flagged cases) are
notoriously hard to evaluate with textbook bias-variance reasoning.

**Q3. What's the first thing you'd check if k-fold cross-validation gives a much
tighter std (e.g. 0.005) than you'd naively expect for a dataset with only 500
rows and 5 folds (100 rows per fold)?**

**Answer:** With only 100 rows per fold, sampling noise alone would typically be
expected to produce meaningfully different scores fold-to-fold (a rule-of-thumb
standard error for a proportion-like metric on n=100 is roughly `√(p(1-p)/100)`,
often several percentage points) — an unusually tight std suggests the folds are
NOT independent samples of the underlying variability, most commonly because of
duplicate or near-duplicate rows spread across multiple folds (the same
information appearing in both a training fold and the fold being tested), or a
grouping structure not respected by the split (e.g. multiple rows per customer,
with different customers' rows ending up correlated across folds if `GroupKFold`
wasn't used when it should have been). First check: `df.duplicated().sum()` and
whether there's a natural grouping key (customer_id, patient_id) that a plain
`KFold` might be splitting inconsistently.

**Q4. Derive what happens to Recall and Precision as the classification threshold
moves from 1.0 down to 0.0, and use that to explain why the ROC and Precision-
Recall curves have different shapes even though they're built from the same
underlying score distribution.**

**Answer:** As threshold t decreases from 1.0 to 0.0, strictly more examples get
predicted positive (monotonic), so TP is non-decreasing and FN is non-increasing —
meaning `Recall = TP/(TP+FN)` is MONOTONICALLY NON-DECREASING as t decreases (it
starts at/near 0 when almost nothing is flagged, and reaches 1.0 when everything
is flagged). Precision has no such monotonicity guarantee: `Precision=TP/(TP+FP)`
can go up OR down as t decreases, because both TP and FP grow, and their RATIO
depends on the local density of positive vs negative examples near each threshold
value — if the next several examples added as t decreases happen to be mostly
negative, precision drops; if mostly positive, precision can even rise. This
non-monotonicity is exactly why PR curves can be jagged/non-smooth even when ROC
curves (built from the always-monotonic TPR, FPR pair) look smooth, and it's the
mechanistic reason PR-AUC is more sensitive to class imbalance and score
calibration quality than ROC-AUC.

**Q5. A colleague argues "our model has R²=0.85 on test data, so it must
generalize well — no need for cross-validation." What's wrong with this reasoning?**

**Answer:** R² computed on a single test split is itself a single sample from a
distribution of possible R² values depending on which rows randomly landed in
that split — exactly the same sampling-variability issue that motivates
cross-validation for any other metric (Q3's SE argument applies here too). A
single R²=0.85 provides no information about how much that number would move
under a different split; it could be 0.85±0.02 (very stable, trustworthy) or
0.85±0.15 (highly split-dependent, meaning the single reported number is close to
meaningless as a generalization estimate). Additionally, R² alone says nothing
about WHERE the errors are concentrated (e.g. an R²=0.85 model could still be
badly biased on a specific, business-critical subpopulation while looking great
in aggregate) — the fix for both issues is the same: cross-validate AND stratify
error analysis by relevant subgroups, never trust a single aggregate number from a
single split as proof of "generalizing well."

---

## Summary

- Always split train/test before any preprocessing. Fit preprocessing on train only
  — wrap it in a `Pipeline` so cross-validation refits it independently per fold.
- Regression metrics: MAE (interpretable), RMSE (penalizes large errors), R²
  (explained variance, itself a single-split-dependent random variable — cross-validate it too).
- Classification: don't use accuracy for imbalanced data — it's provably a
  prevalence-weighted average of TPR/TNR, dominated by whichever class is larger.
  Use F1, ROC-AUC (= P(random positive ranks above random negative), a provable
  theorem, not folklore), or PR-AUC instead.
- Cross-validation gives reliable estimates with uncertainty (mean ± std); an
  unexpectedly tight std often signals duplicate rows or an unrespected grouping structure.
- Bias-variance decomposition of MSE is an EXACT algebraic identity
  (`E[(y-f̂)²] = Bias² + Variance + σ²`), derivable from expanding a squared
  three-term sum and using independence to zero out cross-terms — not an
  approximation or a rule of thumb.
- The test set is used ONCE, at the very end. Never tune on it — and audit every
  feature for point-in-time correctness, the single most common real-world cause
  of a train/production performance gap.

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
