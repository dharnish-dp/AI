# Lesson 07 — Decision Trees & Random Forests

## Goal
Master the most versatile family of ML algorithms. Random forests win more
Kaggle competitions and solve more production problems than any other classical
ML method. Understand them deeply — not just how to call them.

## Prerequisites
Lesson 06 — Linear & Logistic Regression

## After This Lesson You Will Be Able To
- Explain how a decision tree splits data and makes predictions
- Understand why single trees overfit and how random forests fix this
- Tune the key hyperparameters correctly
- Know when to use trees vs linear models

---

## The Decision Tree

### Intuition

A decision tree makes predictions by asking a sequence of yes/no questions:

```
Is sqft > 1500?
├── YES: Is bedrooms > 3?
│   ├── YES: Predict $480,000
│   └── NO:  Predict $390,000
└── NO:  Is location = "downtown"?
    ├── YES: Predict $310,000
    └── NO:  Predict $240,000
```

Each internal node is a question (feature threshold).
Each leaf node is a prediction.
Path from root to leaf = the sequence of rules applied to one sample.

### How the Tree Decides Where to Split

For each potential split (feature + threshold), the tree measures how much
the split reduces impurity.

**For classification — Gini Impurity:**
```
Gini = 1 - Σ pᵢ²

At a node with 50% class A, 50% class B:
  Gini = 1 - (0.5² + 0.5²) = 0.5  (maximum impurity)

At a node with 100% class A:
  Gini = 1 - (1.0²) = 0  (pure node — perfect split)
```

### Watch a Real Split Get Chosen, By Hand

The 50/50 and 100/0 examples above are the two extremes — real splits land
somewhere in between, and the tree picks whichever split shrinks Gini the most.
Ten loan applicants, 3 defaulted ("bad"), 7 paid on time ("good"). Candidate
split: `income > 50k?`

```
PARENT NODE (10 samples: 3 bad, 7 good)
  Gini = 1 - (0.3² + 0.7²) = 1 - (0.09 + 0.49) = 1 - 0.58 = 0.42

Try splitting on "income > 50k":

  LEFT child  (income ≤ 50k, 4 samples: 3 bad, 1 good)
    Gini = 1 - (0.75² + 0.25²) = 1 - (0.5625 + 0.0625) = 0.375

  RIGHT child (income > 50k, 6 samples: 0 bad, 6 good)
    Gini = 1 - (0.0² + 1.0²) = 0.000                    ← PERFECTLY PURE

WEIGHTED IMPURITY AFTER THE SPLIT (weight each child by its share of samples):
  (4/10)×0.375 + (6/10)×0.000 = 0.150 + 0.000 = 0.150

GINI REDUCTION (this is the number the tree actually maximizes):
  0.42 (before) − 0.150 (after) = 0.27   ← a big, worthwhile split
```

That `0.27` isn't a vibe — it's the literal number `DecisionTreeClassifier`
computes for every candidate feature and threshold, every single node, choosing
whichever one maximizes this reduction. A tree "learning that high income
predicts repayment" is nothing more than this arithmetic winning against every
other candidate split at that node.

```python
def gini(counts):
    total = sum(counts)
    return 1 - sum((c/total)**2 for c in counts)

parent = gini([3, 7])                 # 0.42
left, right = gini([3, 1]), gini([0, 6])   # 0.375, 0.0
weighted = (4/10)*left + (6/10)*right      # 0.15
print(f"Gini reduction: {parent - weighted:.3f}")   # 0.270 — matches by hand
```

**For regression — Variance Reduction:**
```
The best split minimizes variance in each resulting subset.
```

The algorithm:
1. Try every possible feature and every possible threshold
2. Compute impurity/variance after the split
3. Choose the split that most reduces impurity
4. Recurse on each resulting subset
5. Stop when a stopping criterion is met (max depth, min samples, etc.)

### Implementing and Training

```python
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import numpy as np

X, y = make_classification(n_samples=500, n_features=5, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Unconstrained tree — will overfit!
tree_deep = DecisionTreeClassifier(random_state=42)
tree_deep.fit(X_train, y_train)
print(f"Depth: {tree_deep.get_depth()}")
print(f"Train accuracy: {accuracy_score(y_train, tree_deep.predict(X_train)):.4f}")
print(f"Test accuracy:  {accuracy_score(y_test,  tree_deep.predict(X_test)):.4f}")
# Train: ~1.00, Test: ~0.79 — overfitting!

# Constrained tree — prevents overfitting
tree_shallow = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=42)
tree_shallow.fit(X_train, y_train)
print(f"Train accuracy: {accuracy_score(y_train, tree_shallow.predict(X_train)):.4f}")
print(f"Test accuracy:  {accuracy_score(y_test,  tree_shallow.predict(X_test)):.4f}")
# Train: ~0.89, Test: ~0.87 — much better generalization
```

### Key Hyperparameters

| Hyperparameter | Effect | Too high | Too low |
|---|---|---|---|
| `max_depth` | Maximum tree depth | Overfit | Underfit |
| `min_samples_leaf` | Min samples in a leaf | Underfit | Overfit |
| `min_samples_split` | Min samples to split | Underfit | Overfit |
| `max_features` | Features considered per split | Overfit | Underfit |

---

## Why Single Trees Overfit

A tree with no depth limit memorizes the training data:

```
Unconstrained tree can create leaves with 1 sample each.
→ Training accuracy = 100%
→ But the tree learned noise, not signal
→ Test accuracy = terrible

The tree is asking: "Is this EXACTLY house #347?" instead of
"Is this house in the $300-400k range?"
```

Decision trees have **high variance** — tiny changes in training data lead to
completely different trees.

The solution: build many trees, average their predictions.

---

## Ensemble Methods — Wisdom of the Crowd

**Key insight:** If one model makes random errors, many models averaged together
cancel out the random errors, leaving only the signal.

```
Model 1 predicts: 380, 402, 421, 399, 390, ...   (with random errors)
Model 2 predicts: 395, 389, 415, 408, 385, ...
Model 3 predicts: 372, 410, 430, 391, 402, ...

Average:          382, 400, 422, 399, 392, ...   (errors cancel out!)
True price:       380, 400, 420, 400, 390        (very close!)
```

For this to work, the models must make **different** errors.
→ Introduce randomness so trees are diverse.

---

## Bagging — Bootstrap Aggregating

Train each tree on a **different random sample** of the training data:

```
Training data: [s1, s2, s3, s4, s5, s6, s7, s8, s9, s10]

Tree 1 trains on: [s1, s3, s3, s7, s2, s9, s5, s1, s8, s6]  (sampled with replacement)
Tree 2 trains on: [s4, s7, s2, s2, s9, s1, s6, s3, s10, s4]
Tree 3 trains on: [s9, s5, s6, s1, s3, s7, s2, s8, s5, s7]
...

Each tree sees different data → makes different errors.
Average (or majority vote) → errors cancel.
```

This is called **bootstrap sampling** — sampling with replacement.

---

## Random Forests — Bagging + Feature Randomness

Random forests add one more twist: at each split, consider only a **random
subset of features**. This makes trees even more diverse:

```
Without feature randomness: all trees tend to split on the same dominant features
With feature randomness:    trees explore different combinations of features

→ More diverse errors → more cancellation → better ensemble
```

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_breast_cancer

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

rf = RandomForestClassifier(
    n_estimators=100,         # number of trees (more = better, up to a point)
    max_depth=None,           # each tree can grow deep (forest prevents overfit)
    max_features='sqrt',      # √(n_features) features per split — the standard
    min_samples_leaf=1,
    n_jobs=-1,                # use all CPU cores
    random_state=42
)
rf.fit(X_train, y_train)

print(f"Train: {rf.score(X_train, y_train):.4f}")
print(f"Test:  {rf.score(X_test,  y_test):.4f}")
```

---

## Feature Importance

Random forests tell you which features matter most:

```python
import pandas as pd

feature_names = load_breast_cancer().feature_names
importances = pd.Series(rf.feature_importances_, index=feature_names)
importances.sort_values(ascending=False).head(10).plot.bar(figsize=(10, 4))
plt.title("Top 10 Most Important Features")
plt.ylabel("Importance (Gini decrease)")
```

**Feature importance = how much each feature reduces impurity on average across all trees.**

This is powerful for:
- Understanding what drives your model's decisions
- Feature selection (drop low-importance features)
- Business insights ("what predicts churn?")

---

## Out-of-Bag (OOB) Score — Free Cross-Validation

Each tree only sees ~63% of training data (bootstrap sample).
The remaining ~37% ("out-of-bag" samples) can evaluate that tree for free.

```python
rf_oob = RandomForestClassifier(n_estimators=100, oob_score=True, random_state=42)
rf_oob.fit(X_train, y_train)
print(f"OOB Score: {rf_oob.oob_score_:.4f}")
# This approximates test performance without needing a separate validation set
```

---

## When to Use Trees vs Linear Models

| Situation | Use Trees (RF) | Use Linear Models |
|---|---|---|
| Non-linear patterns | ✅ | ❌ |
| Mixed feature types (numeric + categorical) | ✅ | Needs encoding |
| Lots of irrelevant features | ✅ (ignores them) | Needs regularization |
| Need to interpret coefficients | ❌ | ✅ |
| Very high-dimensional sparse data (text) | ❌ slow | ✅ |
| Small dataset (< 500 samples) | ❌ (prone to overfit) | ✅ |
| Need probabilistic outputs | ❌ (not calibrated) | ✅ |
| Speed matters at inference | ❌ (100+ trees) | ✅ |

**Rule of thumb:** Start with a random forest for tabular data.
If you need interpretability, try logistic/linear regression.
If linear fails and RF succeeds, consider gradient boosting (Lesson 08).

---

## Summary

- Decision tree: sequence of threshold questions, chosen to minimize impurity
- Single trees overfit (high variance) — use max_depth and min_samples_leaf to control
- Bagging: train multiple trees on different bootstrap samples, average predictions
- Random forests: bagging + random feature subsets = much more diverse trees
- OOB score = free validation estimate
- Feature importances reveal what your model actually uses

---

## Check Your Understanding — Q&A

### Q1. A decision tree with max_depth=1 (called a "stump") gets 65% test accuracy. An unconstrained tree gets 62% test accuracy. Explain.

**Answer:** The unconstrained tree is overfitting. It memorized the training data, including
noise, so it generalizes poorly. The shallow stump underfits slightly but learns the
strongest single signal in the data. The unconstrained tree learned more complex
patterns that are specific to training data and don't generalize. In practice,
max_depth is one of the most important hyperparameters to tune.

---

### Q2. Why does increasing the number of trees in a random forest always help (or at least not hurt)?

**Answer:** More trees reduce variance further — more diverse predictions to average.
Adding tree #101 to a 100-tree forest will slightly improve or maintain performance —
it can't hurt because you're averaging more independent estimates. The marginal
gain decreases rapidly (going from 10→100 trees helps a lot; 100→1000 trees
helps a little). Computational cost increases linearly, so 100-500 trees is
typically the practical sweet spot.

---

### Q3. Feature importance shows feature X has 0.0 importance. Can you safely drop it?

**Answer:** Usually yes, but verify. Random forest importance can be biased against
correlated features — if feature Y contains the same information as X, one might
get all the importance and the other gets 0. Also, importance measures in-sample
relevance — a feature that's uninformative for this training set might matter in
production. Check with permutation importance as a secondary measure before dropping.

---

### Q4. Random forests don't need feature scaling. Why?

**Answer:** Decision trees split on thresholds (">1500 sqft"), not on distances or
dot products. Whether sqft is 1500 or 0.0 (after standardization), the relative
ordering of values is preserved, so the optimal split threshold is found either way.
Linear models and neural networks use dot products — scale affects the magnitude
of the dot product, so scaling is critical for those methods.

---

## Hands-On Practice Tasks

### Task 1 — Visualize Decision Boundaries

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

X, y = make_moons(n_samples=500, noise=0.3, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

def plot_decision_boundary(model, X, y, ax, title):
    h = 0.02
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.3, cmap='RdBu')
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap='RdBu', edgecolors='k', s=20)
    ax.set_title(title)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Overfit tree
tree_deep = DecisionTreeClassifier(random_state=42)
tree_deep.fit(X_train, y_train)
plot_decision_boundary(tree_deep, X, y, axes[0],
    f'Deep Tree\nTrain:{tree_deep.score(X_train,y_train):.2f} Test:{tree_deep.score(X_test,y_test):.2f}')

# Shallow tree
tree_shallow = DecisionTreeClassifier(max_depth=4, random_state=42)
tree_shallow.fit(X_train, y_train)
plot_decision_boundary(tree_shallow, X, y, axes[1],
    f'Shallow Tree (depth=4)\nTrain:{tree_shallow.score(X_train,y_train):.2f} Test:{tree_shallow.score(X_test,y_test):.2f}')

# Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
plot_decision_boundary(rf, X, y, axes[2],
    f'Random Forest (100 trees)\nTrain:{rf.score(X_train,y_train):.2f} Test:{rf.score(X_test,y_test):.2f}')

plt.tight_layout()
plt.savefig('decision_boundaries.png', dpi=100, bbox_inches='tight')
print("Saved decision_boundaries.png")
print("\nObservation: Deep tree has jagged boundaries (memorized training data)")
print("Random Forest has smooth boundaries (learned the true pattern)")
```

---

### Task 2 — Find Optimal Hyperparameters for Random Forest

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
import numpy as np

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Note: Random Forest doesn't need scaling, but let's compare
param_grid = {
    'n_estimators':      [50, 100, 200, 300],
    'max_depth':         [3, 5, 7, 10, None],
    'min_samples_leaf':  [1, 2, 5, 10],
    'max_features':      ['sqrt', 'log2', 0.5],
    'min_samples_split': [2, 5, 10],
}

rf = RandomForestClassifier(random_state=42, n_jobs=-1)
search = RandomizedSearchCV(
    rf, param_grid,
    n_iter=50,
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    scoring='roc_auc',
    n_jobs=-1,
    random_state=42,
    verbose=1
)
search.fit(X_train, y_train)

print(f"\nBest params: {search.best_params_}")
print(f"Best CV AUC: {search.best_score_:.4f}")
print(f"Test AUC:    {search.score(X_test, y_test):.4f}")

# Feature importance
best_rf = search.best_estimator_
import pandas as pd
importance_df = pd.DataFrame({
    'feature': load_breast_cancer().feature_names,
    'importance': best_rf.feature_importances_
}).sort_values('importance', ascending=False)
print(f"\nTop 5 features:\n{importance_df.head()}")
```

---

## What Top 1% Engineers Know

**1. Random Forest is your most reliable first model for any tabular data.**
No scaling needed. Handles missing values moderately well. Robust to outliers. Good OOB estimate.
Feature importances included. If RF doesn't beat your baseline, your data is the problem.

**2. The number of trees is never a hyperparameter worth spending time on.**
With enough trees (100-300), performance plateaus. Use early stopping in gradient boosting
for the number of trees. For random forests, 100 is almost always fine.

**3. Feature importance ≠ causation.**
High feature importance means the feature is useful for prediction. It doesn't mean the feature
causes the outcome. A feature correlated with the true cause will get high importance even
if you could never use it for intervention. Don't confuse predictive importance with causal importance.
