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

### Entropy and Information Gain — The Other Impurity Measure

Gini isn't the only option. `DecisionTreeClassifier(criterion='entropy')` uses
Shannon entropy instead, derived from information theory: the number of bits
needed, on average, to identify the class of a random sample from the node.

```
Entropy = -Σ pᵢ log₂(pᵢ)

At a node with 50% A, 50% B:
  Entropy = -(0.5*log₂0.5 + 0.5*log₂0.5) = -(0.5*(-1) + 0.5*(-1)) = 1.0 bit (max)

At a node with 100% A:
  Entropy = -(1.0*log₂1.0) = -(1.0*0) = 0.0 bits (pure — no uncertainty left)
```

**Information Gain** = entropy(parent) − weighted average entropy(children), the
direct entropy analogue of Gini reduction. Recompute the loan example (3 bad, 7
good) with entropy instead of Gini to see they agree on the winning split but
disagree on the exact number:

```
PARENT (3 bad, 7 good):
  Entropy = -(0.3*log₂0.3 + 0.7*log₂0.7) = -(0.3*(-1.737) + 0.7*(-0.5146))
          = -(-0.5211 + -0.3602) = 0.8813 bits

LEFT child (income ≤ 50k: 3 bad, 1 good):
  Entropy = -(0.75*log₂0.75 + 0.25*log₂0.25) = -(0.75*(-0.415) + 0.25*(-2.0))
          = -(-0.3113 + -0.5) = 0.8113 bits

RIGHT child (income > 50k: 0 bad, 6 good):
  Entropy = -(0.0*log₂0.0 + 1.0*log₂1.0) = 0.0 bits   (define 0*log(0) = 0 by convention)

WEIGHTED CHILD ENTROPY: (4/10)*0.8113 + (6/10)*0.0 = 0.3245

INFORMATION GAIN: 0.8813 - 0.3245 = 0.5568 bits
```

Gini reduction (0.27) and information gain (0.557 bits) are on different numeric
scales — Gini's max is 0.5 for a binary problem, entropy's max is 1.0 bit — but
both measure "how much this split reduces disorder," and both algorithms pick the
same winning split on well-separated data like this. In practice they rarely
disagree on which split to choose; Gini is used more often by default because it
avoids the `log` computation (marginally faster at scale, no real accuracy
difference in most benchmarks).

**For regression — Variance Reduction:**
```
The best split minimizes variance in each resulting subset.
```

### Hand-Computed Regression Split — Variance Reduction With Real Numbers

Variance reduction is the regression analogue of Gini reduction: instead of class
proportions, use `Var(y) = (1/n)Σ(yᵢ-ȳ)²` in each node. Six houses, target = price
($k): `[200, 220, 300, 310, 480, 500]`. Candidate split: `sqft > 1750?` giving
LEFT=[200,220,300,310] (small houses), RIGHT=[480,500] (large houses).

```
PARENT variance (n=6, mean = (200+220+300+310+480+500)/6 = 2010/6 = 335.0):
  Var = (1/6)*[(200-335)²+(220-335)²+(300-335)²+(310-335)²+(480-335)²+(500-335)²]
      = (1/6)*[18225+13225+1225+625+21025+27225]
      = (1/6)*81550 = 13591.67

LEFT child variance (n=4, mean = (200+220+300+310)/4 = 1030/4 = 257.5):
  Var = (1/4)*[(200-257.5)²+(220-257.5)²+(300-257.5)²+(310-257.5)²]
      = (1/4)*[3306.25+1406.25+1806.25+2756.25]
      = (1/4)*9275 = 2318.75

RIGHT child variance (n=2, mean = (480+500)/2 = 490.0):
  Var = (1/2)*[(480-490)²+(500-490)²] = (1/2)*[100+100] = 100.0

WEIGHTED CHILD VARIANCE: (4/6)*2318.75 + (2/6)*100.0 = 1545.83 + 33.33 = 1579.17

VARIANCE REDUCTION: 13591.67 - 1579.17 = 12012.5
```

That massive reduction (from ~13,592 down to a weighted ~1,579) is why the tree
greedily picks this split — it separates the two visually distinct price clusters
almost perfectly. `sklearn`'s `DecisionTreeRegressor` scans every feature and every
candidate threshold (each midpoint between consecutive sorted values), computes
exactly this reduction for each, and keeps the maximum — identical mechanics to the
classification case, just swapping Gini for variance.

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

### Deriving Why Bagging Reduces Variance (the Actual Formula)

"Averaging cancels errors" is not just an analogy — it follows from the variance of
a sum formula, derived below with no steps skipped.

**Setup.** Let each of B trees produce a prediction with variance σ² (each tree
individually is a high-variance, low-bias estimator) and let ρ be the average
pairwise correlation between any two trees' predictions (trees trained on
overlapping bootstrap samples are NOT independent — they share ~63% of their data on
average, so ρ > 0). The forest's prediction is the average: `f̄ = (1/B)Σf_b`.

**Step 1 — variance of a sum, in general.** For random variables X₁...Xᵦ:

```
Var(ΣXᵦ) = ΣVar(Xᵦ) + ΣᵢΣⱼ≠ᵢ Cov(Xᵢ,Xⱼ)
```

**Step 2 — apply to the average `f̄ = (1/B)Σf_b`.** Using `Var(aX) = a²Var(X)`:

```
Var(f̄) = (1/B²) Var(Σf_b) = (1/B²)[ΣVar(f_b) + ΣᵢΣⱼ≠ᵢCov(fᵢ,fⱼ)]
```

**Step 3 — substitute in σ² and ρ.** There are B terms of `Var(f_b)=σ²`, and
`B(B-1)` ordered pairs (i≠j) each with `Cov(fᵢ,fⱼ) = ρσ²` (definition of correlation:
`ρ = Cov(fᵢ,fⱼ)/σ²` when both variances equal σ²):

```
Var(f̄) = (1/B²)[B·σ² + B(B-1)·ρσ²]
        = (1/B²)·B·σ²[1 + (B-1)ρ]
        = (σ²/B)[1 + (B-1)ρ]
```

**Step 4 — expand and simplify** into the standard two-term form:

```
Var(f̄) = (σ²/B) + (σ²/B)(B-1)ρ = σ²/B + ρσ²(B-1)/B

As B → ∞:  (B-1)/B → 1, so Var(f̄) → ρσ²  (NOT zero!)
```

**This is the single most important number in ensemble theory.** As you add more
trees, the `σ²/B` term (the part driven by *independent* noise) shrinks toward
zero — this is the "averaging cancels errors" effect. But the `ρσ²(B-1)/B` term
converges to `ρσ²`, a floor that no amount of additional trees can push below,
because it comes from the *shared* signal (and shared bootstrap overlap) across
trees. This is exactly why random forests add feature-subsampling on top of
bagging: reducing ρ (by decorrelating trees via random feature subsets) lowers that
irreducible floor, which bagging alone cannot touch. Concretely: if σ²=100 and
ρ=0.3, then even with B=1000 trees, `Var(f̄) ≈ ρσ² = 30` — the variance can never
go below 30 no matter how many trees you add, whereas with feature randomness
pushing ρ down to 0.1, the floor drops to 10, a real, quantifiable improvement.

### Degenerate Case — a Node Where No Split Reduces Impurity

Not every node has a useful split. Consider 4 samples where the label is a perfect
XOR of two binary features (a classic case that trips up greedy, single-feature-at-
a-time splitting):

```
x1  x2  y
0   0   0
0   1   1
1   0   1
1   1   0
```

Try splitting on x1 alone:

```
PARENT Gini = 1 - (0.5²+0.5²) = 0.5   (2 of each class)
LEFT (x1=0): y=[0,1] → Gini = 1-(0.5²+0.5²) = 0.5
RIGHT (x1=1): y=[1,0] → Gini = 1-(0.5²+0.5²) = 0.5
WEIGHTED: (2/4)*0.5 + (2/4)*0.5 = 0.5
GINI REDUCTION: 0.5 - 0.5 = 0.0   ← this split is USELESS
```

Splitting on x2 alone gives the identical result (0.0 reduction) by symmetry. A
greedy, axis-aligned, single-feature-per-node tree literally cannot find ANY split
at the root that reduces impurity at all — every candidate split ties at 0.0 gain —
even though the data is perfectly, deterministically separable by combining both
features (XOR is 100% learnable, just not by one threshold at a time). A naive
implementation that requires strictly positive gain to split will refuse to split
this node and output a useless majority-vote leaf (50/50, i.e. undefined/random
tie-break). sklearn's default behavior is to pick a split anyway (ties are broken
arbitrarily, e.g. by feature order) — meaning it WILL still eventually split (since
its stopping rule is impurity==0 or max_depth, not "gain>0"), each split just does
nothing useful, and only a full-depth tree (splitting on x1 then x2 in sequence)
recovers perfect classification. This is exactly the mechanism behind the folk
wisdom "trees struggle with XOR-like feature interactions" — it's not that trees
can't represent XOR (a depth-2 tree does, perfectly), it's that greedy single-step
impurity reduction provides zero gradient signal toward finding it, so shallow
trees or aggressively-pruned trees will miss it entirely.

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

## Failure Modes & Production War Stories

**1. A random forest with `n_estimators=500` took 40 minutes to score 10 million
rows in production, blowing a 5-minute SLA, while training took only 3 minutes.**
Root cause: inference cost scales as `O(n_samples × n_trees × avg_depth)` — with
500 unconstrained trees each reaching depth ~30 on a large dataset, scoring 10M rows
meant 10M × 500 × 30 ≈ 150 billion node traversals. Training is embarrassingly
parallel across trees and was run on a 32-core box, hiding the true cost; inference
in the serving environment ran the trees mostly sequentially (a single-threaded
Java scoring service using a ported model). Diagnosed by profiling per-tree
inference latency (0.0048s/row/tree measured, matching the back-of-envelope
estimate) and multiplying by 500 trees. Fix: dropped to `n_estimators=100` (3.4×
speedup, AUC dropped only 0.002 per the variance-floor argument above) and
`max_depth=12` (further cuts depth-driven cost, AUC unaffected since the floor was
already dominated by ρσ², not tree depth).

**2. Feature importance ranked a `customer_id`-derived hash feature as the #1 most
important predictor of churn — a textbook data leak.** A feature engineering step
accidentally included a column derived from `customer_id % 1000` that happened to
correlate with an artifact of how customer IDs were assigned during a specific
enrollment campaign (which itself correlated with churn due to unrelated timing).
The random forest exploited this near-perfect but meaningless signal, reaching 0.97
AUC in offline validation. Diagnosed because feature importance put a plausible-
sounding but semantically meaningless feature at rank #1 (importance 0.31, next
closest legitimate feature at 0.04) — a huge, suspicious gap. Fix: removed all
ID-derived features and any feature computed after the label's time cutoff; AUC
dropped to a more realistic 0.79, which then held up in live A/B testing (the 0.97
model, deployed briefly, showed no lift at all — confirming the leak).

**3. Two nearly identical categorical features (`state` and `state_abbrev`, both
encoding the same 50-value information) split the feature importance roughly in
half between them, making each individually look unimportant.** Business
stakeholders concluded "location doesn't matter for this model" based on both
features individually ranking outside the top 15 (importance ~0.015 each). Random
forest importance is measured per-feature at the moment it's used in a split — when
two columns carry redundant information, the algorithm essentially flips a coin
about which one to use at each node, diluting the combined signal's apparent
importance by roughly half in each column. Diagnosed by dropping one of the two
duplicate columns and rerunning: the surviving column's importance roughly doubled
(0.015 → 0.029), and running permutation importance on the *pair jointly*
(shuffling both together) showed a combined importance of 0.031 — confirming the
"location matters, just split across two redundant encodings" hypothesis. Fix:
deduplicate correlated categorical encodings before computing/reporting importance.

**4. `RandomForestRegressor` predicted a flat $340k for every house priced above
$900k, even though the training data went up to $4M.** Root cause: decision trees
can only predict the mean of the training labels that land in a given leaf — they
cannot extrapolate beyond the range of y values seen during training in the
relevant region of feature space, unlike linear regression. Because only ~8 of
50,000 training rows had price > $900k, and those 8 rows scattered thinly across
many different leaves (each averaging with lower-priced neighbors), no leaf
contained a coherent "very expensive house" signal, and predictions for the luxury
segment regressed sharply toward a much lower typical value. Diagnosed by plotting
predicted vs actual for the top 1% of prices, revealing severe underprediction
specifically in that range (a residual plot showing systematic bias, not random
noise). Fix: either stratify/oversample rare high-price examples, model log(price)
to compress the extreme tail, or fit a separate specialist model for the luxury
segment.

**5. Cross-validated AUC of 0.91 on a stratified 5-fold split collapsed to 0.68 in
production, one month after deployment.** The dataset had a strong temporal
component (transaction fraud detection); standard k-fold CV shuffled rows randomly,
letting the model "see the future" — rows from March could end up in the training
fold while predicting on rows from January, silently leaking information about
fraud patterns and merchant behavior that hadn't happened yet relative to the test
row's timestamp. Diagnosed by switching to a time-based (forward-chaining) split
and re-measuring: CV AUC dropped to 0.71 on the *same* data, immediately closer to
the production number, confirming that the original stratified k-fold estimate was
optimistic due to temporal leakage rather than a genuine drop in model quality. Fix:
always use `TimeSeriesSplit` (or a manual chronological holdout) for any dataset
with a time dimension, never plain k-fold.

---

## Interview-Level Drills

**Q1. Derive, from the variance-of-a-sum formula, why increasing `n_estimators`
beyond a few hundred trees rarely improves a random forest, and connect this to the
feature-subsampling parameter `max_features`.**

**Answer:** From the derivation above, `Var(f̄) = σ²/B + ρσ²(B-1)/B`. As B grows from
100 to 1000, the first term shrinks by 10× (say from 1.0 to 0.1, if σ²=100), but the
second term is already close to its asymptote `ρσ²` — for typical ρ≈0.2-0.4 in
practice, going from B=100 to B=1000 changes the second term by less than 1%
relative. So almost all of the achievable variance reduction happens in the first
100-300 trees; beyond that you're paying linear compute cost for a term that's
already converged. `max_features` (feature subsampling) is the only lever that
changes ρ itself — lowering it decorrelates trees more (they're forced to consider
different feature subsets), which lowers the irreducible floor `ρσ²`, unlike
`n_estimators` which can never touch it.

**Q2. Why does a decision tree with `min_samples_leaf=1` inevitably overfit noisy
data, and derive what happens to bias and variance as you increase this parameter
from 1 to n (the full dataset size)?**

**Answer:** At `min_samples_leaf=1`, every leaf's prediction is a function of a
single training point — for regression, the prediction literally equals that one
point's label; for classification, it's a 100%-confidence vote for that one point's
class. This means the model's variance (how much predictions would change on a
resampled training set) is maximal, because swapping out even one training point
changes at least one leaf's prediction entirely, and bias is minimal (the model can
represent any function the tree structure allows). As `min_samples_leaf` increases
toward n, every leaf's prediction becomes an average over more points — variance
decreases monotonically (more data per estimate = more stable estimate, by the
standard `Var(mean) = σ²/n` shrinkage) while bias increases monotonically (at the
extreme, `min_samples_leaf=n` forces a single root leaf predicting the global
mean/mode for every input, which is maximally biased but zero variance). This is a
direct, tunable bias-variance trade-off knob, distinct from `max_depth` (which
controls the trade-off via tree structure/depth rather than leaf sample count).

**Q3. What's the first thing you'd check if a random forest's OOB score is
significantly higher than its performance on a proper held-out test set?**

**Answer:** First check whether the held-out test set has a distribution shift or
temporal leakage issue relative to training — but more specifically for OOB: check
whether there's any row-level duplication or near-duplication in the dataset (e.g.
the same customer appearing multiple times as separate "rows" due to a join bug, or
augmented/near-identical synthetic rows). OOB score for a given tree is computed
on samples NOT in that tree's bootstrap draw — but if duplicate or near-duplicate
rows exist elsewhere in the dataset, a "held-out" OOB row might still be
effectively present (as a near-duplicate) in the tree's training bootstrap,
inflating the OOB estimate artificially. This is functionally identical to the
train/test leakage problem in k-fold CV, just harder to notice because OOB looks
like a free, automatic validation signal. Second check: verify OOB and test set
are drawn from the same time period/population — OOB is inherently drawn from the
same distribution as training by construction, so any drift makes a proper
out-of-time test set score lower for reasons that have nothing to do with the OOB
methodology being wrong.

**Q4. Why do decision trees need no feature scaling, but gradient boosted trees
built on top of them can still be sensitive to feature *transformations* like
log-scaling? What's the actual mechanism?**

**Answer:** A single tree's split-finding only cares about the *rank order* of
values within a feature column (it scans thresholds between sorted values), so any
monotonic transformation (linear scaling, log, min-max) that preserves rank order
produces the *identical* tree — this is why scaling is a genuine no-op for trees.
However, this only holds within a single feature's own column. Gradient boosting
(Lesson 08) fits successive trees to residuals, and while each individual tree is
still scale-invariant to its own inputs, transformations that change the *relative
spacing* between values within one feature (e.g. log-transforming a heavily
right-skewed feature) change WHICH thresholds are candidates and can change how
evenly split points are distributed across the value range, occasionally changing
which split the greedy algorithm finds first when there are near-ties in impurity
reduction — a second-order effect, not a fundamental scale-sensitivity, but real
enough to occasionally shift results by a percentage point or two on skewed
features with heavy ties.

**Q5. A colleague suggests using `max_depth=None` (fully grown trees) for every
random forest "because the ensemble prevents overfitting anyway." Where does this
reasoning break down at scale?**

**Answer:** The ensemble reduces variance, not compute cost, and does NOT drive the
correlation floor `ρσ²` to zero (per the derivation above) — so fully-grown,
maximally-overfit individual trees still contribute their full σ² and ρ to the
ensemble's variance, they're just averaged down rather than eliminated. More
practically, unconstrained depth means each of, say, 300 trees can reach depth
30-40 on a large dataset, multiplying training and inference cost dramatically (as
in war story #1 above) for often negligible accuracy gain, because the marginal
information in leaves below depth ~15-20 is frequently just noise-fitting that
bagging was already going to average away regardless of whether it happened at
depth 15 or depth 35. The right mental model: `max_depth` and `min_samples_leaf`
control per-tree cost and per-tree overfitting; `n_estimators` and `max_features`
control ensemble-level variance reduction — treating "the ensemble fixes
overfitting" as a reason to skip per-tree regularization ignores the very real
compute cost and ignores that variance reduction has a floor, not a guarantee of
zero.

---

## Summary

- Decision tree: sequence of threshold questions, chosen to minimize impurity (Gini,
  entropy/information gain, or variance reduction for regression — same mechanics).
- Single trees overfit (high variance) — use max_depth and min_samples_leaf to control.
- Bagging: train multiple trees on different bootstrap samples, average predictions;
  the variance of the average is `σ²/B + ρσ²(B-1)/B`, which converges to a floor of
  `ρσ²` that adding more trees cannot reduce — only decorrelating trees (feature
  subsampling) can.
- Random forests: bagging + random feature subsets = lower ρ = lower variance floor.
- OOB score = free validation estimate, but can be inflated by duplicate/near-duplicate rows.
- Feature importances reveal what your model actually uses, but are diluted by
  correlated/redundant features and vulnerable to data leaks (an implausibly
  dominant feature is a red flag, not a win).
- Trees cannot extrapolate beyond the label range seen in leaf-relevant training data.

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
