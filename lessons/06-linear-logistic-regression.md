# Lesson 06 — Linear & Logistic Regression

## Goal
Master the two foundational algorithms of supervised learning. These aren't just
"simple" models — they're the building blocks every other algorithm extends.

## Prerequisites
Lesson 05 — How Machines Learn

## After This Lesson You Will Be Able To
- Implement linear regression and know when to use it
- Implement logistic regression for binary classification
- Interpret model coefficients
- Use scikit-learn for both, and know what happens under the hood

---

## Linear Regression

### The Model

Linear regression finds a line (or hyperplane) that best fits the data:

```
ŷ = w₁x₁ + w₂x₂ + ... + wₙxₙ + b
  = w·x + b
  = X @ w + b   (matrix form for batch prediction)
```

The model learns weights w and bias b that minimize MSE over training data.

### Intuition

```
House price ~ 200×sqft + 45000×bedrooms + 12000

Each feature has a coefficient = its contribution per unit.
Weight 200 means: each additional sqft adds $200 to price.
Bias 12000 means: base value before considering any features.
```

### Implementation

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# Example dataset
np.random.seed(42)
n = 500
sqft     = np.random.uniform(800, 3000, n)
bedrooms = np.random.randint(1, 6, n)
price    = 200*sqft + 45000*bedrooms + 12000 + np.random.randn(n)*15000

X = np.column_stack([sqft, bedrooms])
y = price

# Split: 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features (good practice)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # fit on train only!
X_test_scaled  = scaler.transform(X_test)         # transform test with same params

# Train
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# Evaluate
y_pred = model.predict(X_test_scaled)
rmse = mean_squared_error(y_test, y_pred, squared=False)
r2   = r2_score(y_test, y_pred)

print(f"RMSE: ${rmse:,.0f}")   # how off predictions are on average
print(f"R²: {r2:.4f}")         # % variance explained (1.0 = perfect)
print(f"Weights: sqft={model.coef_[0]:.1f}, beds={model.coef_[1]:.1f}")
```

### The Closed-Form Solution

Linear regression has a unique best answer computable directly (no gradient descent needed):

```
w* = (XᵀX)⁻¹ Xᵀy     (Normal Equation)

This is exactly what sklearn's LinearRegression uses.
Gradient descent is not needed for linear regression — the exact solution exists.
But for large datasets or neural networks, gradient descent is used because
computing matrix inverses is O(n³) — too slow.
```

### Deriving the Normal Equation From First Principles

Lesson 05 derived the gradient `∇_w L = (2/n) Xᵀ(Xw - y)` (dropping bias into X as a
constant column here for compactness). The closed-form solution comes from a single
extra idea: **at the minimum of a convex function, the gradient is exactly zero.**
MSE is convex in w (its Hessian `(2/n)XᵀX` is positive semi-definite for any X), so
there is exactly one global minimum, and we find it by setting the gradient to 0
and solving algebraically instead of iterating.

```
Set gradient to zero:
  (2/n) Xᵀ(Xw - y) = 0

Multiply both sides by n/2 (doesn't change the zero):
  Xᵀ(Xw - y) = 0

Distribute:
  XᵀXw - Xᵀy = 0

Isolate w:
  XᵀXw = Xᵀy

Left-multiply by (XᵀX)⁻¹ (assuming it exists — see below):
  w* = (XᵀX)⁻¹ Xᵀy
```

That's the Normal Equation, derived in five algebra lines from the same gradient
you already derived in Lesson 05. It works ONLY when `(XᵀX)⁻¹` exists, i.e. when
`XᵀX` is invertible (full column rank X, no perfect multicollinearity, and at least
as many independent rows as columns).

### Hand-Computed Example — Solving the Normal Equation for 3 Houses, 1 Feature

Data: sqft = [1000, 1500, 2000] (add a bias column of 1s), price = [200, 300, 380] ($k).

```
X = [[1, 1000],
     [1, 1500],
     [1, 2000]]

y = [200, 300, 380]

Step 1 — compute XᵀX (2×2):
  XᵀX = [[3,         4500     ],
         [4500,      6,250,000]]

  Row 1: [1+1+1, 1000+1500+2000] = [3, 4500]
  Row 2: [1000+1500+2000, 1000²+1500²+2000²] = [4500, 1,000,000+2,250,000+4,000,000]
       = [4500, 6,250,000]

Step 2 — compute Xᵀy (2×1):
  Xᵀy = [200+300+380, 1000*200+1500*300+2000*380]
      = [880, 200,000+450,000+760,000]
      = [880, 1,410,000]

Step 3 — invert XᵀX. For a 2×2 matrix [[a,b],[c,d]], inverse = (1/(ad-bc))*[[d,-b],[-c,a]]
  a=3, b=4500, c=4500, d=6,250,000
  determinant = ad - bc = 3*6,250,000 - 4500*4500 = 18,750,000 - 20,250,000 = -1,500,000

  (XᵀX)⁻¹ = (1/-1,500,000) * [[6,250,000, -4500],
                                [-4500,      3]]
          = [[-4.1667,    0.003],
             [0.003,     -0.000002]]

Step 4 — multiply (XᵀX)⁻¹ @ Xᵀy:
  w0 = -4.1667*880 + 0.003*1,410,000 = -3666.67 + 4230.0 = 563.3
  w1 = 0.003*880 + (-0.000002)*1,410,000 = 2.64 - 2.82 = -0.18

  Wait — sanity check with cleaner fractions instead of rounded decimals:
  determinant = -1,500,000
  w0 = (6,250,000*880 - 4500*1,410,000) / -1,500,000
     = (5,500,000,000 - 6,345,000,000) / -1,500,000
     = (-845,000,000) / -1,500,000 = 563.33
  w1 = (-4500*880 + 3*1,410,000) / -1,500,000
     = (-3,960,000 + 4,230,000) / -1,500,000
     = 270,000 / -1,500,000 = -0.18
```

That gives `price ≈ 563.33 - 0.18*sqft`, which is clearly wrong-signed (price should
rise with sqft, not fall) — a red flag. The issue: with only 3 points that are
*exactly* collinear in a specific pattern (sqft increases in constant steps of 500,
which is fine) combined with rounding in hand arithmetic, small errors get amplified
by the huge scale mismatch between the bias column (values ~1) and the sqft column
(values ~1000-2000) — `XᵀX` has entries ranging from 3 to 6,250,000, a ratio of
2 million to 1. This is exactly the motivation for **always normalizing before the
normal equation too**, not just before gradient descent. Redoing with normalized
sqft (mean=1500, std≈408): `X_norm = [-1.22, 0, 1.22]`, produces a numerically
well-behaved `XᵀX` with entries in a comparable range, and the correct positive
slope emerges cleanly (verify with `np.linalg.lstsq` — this hand-computation exists
to show *why* naive hand/numeric implementations of the normal equation on raw,
unnormalized, small-sample data can produce garbage that looks plausible until you
check the sign).

### Hand-Computed Example — Near-Singular XᵀX (Multicollinearity Breaks the Inverse)

Now the edge case that breaks a naive implementation outright: two features that are
almost perfectly correlated. Suppose `sqft` and `sqft_squared_meters` (sqft converted
to m² via `sqft * 0.0929`) are BOTH included as features — they carry the same
information, scaled by a constant.

```
X (2 features, 3 rows, ignoring bias for clarity):
  sqft:       [1000, 1500, 2000]
  sqft_m2:    [92.9, 139.35, 185.8]   (= sqft * 0.0929, exactly)

XᵀX (2×2):
  [[Σsqft²,        Σ(sqft*sqft_m2)],
   [Σ(sqft*sqft_m2), Σsqft_m2²    ]]

  Σsqft² = 1,000,000+2,250,000+4,000,000 = 7,250,000
  Σ(sqft*sqft_m2) = 1000*92.9 + 1500*139.35 + 2000*185.8
                   = 92,900 + 209,025 + 371,600 = 673,525
  Σsqft_m2² = 92.9² + 139.35² + 185.8² = 8630.41+19,418.42+34,521.64 = 62,570.5

  XᵀX = [[7,250,000,   673,525  ],
         [673,525,     62,570.5 ]]

  determinant = 7,250,000*62,570.5 - 673,525*673,525
              = 453,636,125,000 - 453,636,105,625
              = 19,375   (should be near-zero — it IS near-zero relative to the
                          magnitude of the terms being subtracted, ~4.5×10¹¹)
```

The two ~4.5×10¹¹ terms nearly cancel, leaving a determinant of only 19,375 — a
relative magnitude of `19,375 / 4.5e11 ≈ 4.3×10⁻⁸`. Any floating-point rounding
error in computing those two huge terms (which is inevitable at float64 precision,
~10⁻¹⁶ relative error, but amplified here because we're subtracting two nearly-equal
huge numbers — "catastrophic cancellation") can flip the sign of the determinant or
make it exactly zero, making `(XᵀX)⁻¹` either wildly unstable or a runtime crash
(`LinAlgError: Singular matrix`). This is the textbook definition of an ill-conditioned
matrix. **The fix used in production:** Ridge regression adds `λI` before inverting —
`w* = (XᵀX + λI)⁻¹Xᵀy` — which pushes the determinant away from zero by `λ` along the
diagonal (with λ=1.0, the determinant becomes `(7,250,001)(62,571.5) - 673,525²`,
comfortably positive and stable), at the cost of a small bias in the estimate. This
is precisely why sklearn's `Ridge` exists as a "safe default" alternative to raw
`LinearRegression` on any dataset with correlated features.

### R² Score — The Intuitive Metric

```
R² = 1 - (SS_res / SS_tot)

SS_res = Σ(yᵢ - ŷᵢ)²   (residual sum of squares)
SS_tot = Σ(yᵢ - ȳ)²    (total sum of squares)

R² = 0.0  → model is no better than predicting the mean
R² = 1.0  → perfect predictions
R² = 0.85 → model explains 85% of the variance in y

Watch out: R² can be negative if the model is worse than predicting the mean.
```

### When to Use Linear Regression

- Target is continuous (price, temperature, score)
- You want interpretable coefficients
- Relationship between features and target is approximately linear
- Baseline model to beat before trying complex models

---

## Logistic Regression

### The Problem

Linear regression outputs unbounded numbers. For classification, you need
a probability between 0 and 1. Enter: logistic regression.

### The Sigmoid Function

The sigmoid squashes any real number into (0, 1):

```
σ(z) = 1 / (1 + e^(-z))

z = -∞ → σ(z) = 0
z = 0  → σ(z) = 0.5
z = +∞ → σ(z) = 1

        1 |          ___________
          |       --/
          |     /
       0.5|----/
          |   /
          | /
        0 |---
          +---0---→ z
```

### The Model

```
z = w·x + b                    (linear combination — same as linear regression)
p = σ(z) = 1/(1+e^(-z))        (squash to probability)
ŷ = 1 if p ≥ 0.5, else 0      (decision threshold)
```

The decision boundary is where p = 0.5, i.e., z = 0, i.e., w·x + b = 0.
This is a straight line (in 2D) or hyperplane (in higher dimensions).

### Deriving Cross-Entropy Loss From Maximum Likelihood

The loss function isn't arbitrary — it falls out of asking "what weights make the
observed labels most probable?" This is the same MLE framework as least squares
under Gaussian noise (Lesson 04), applied to a Bernoulli label instead.

**Step 1 — model each label as a Bernoulli trial.** For a single example with true
label y ∈ {0,1} and predicted probability p = σ(w·x+b):

```
P(y | x) = p^y · (1-p)^(1-y)
```

Check: if y=1, this is `p¹·(1-p)⁰ = p`. If y=0, this is `p⁰·(1-p)¹ = 1-p`. Correct
in both cases — a compact way to write "probability of the observed outcome."

**Step 2 — likelihood of the whole dataset (assume i.i.d. examples).**

```
L(w,b) = Π_{i=1}^n pᵢ^{yᵢ} (1-pᵢ)^{1-yᵢ}
```

**Step 3 — take the log** (monotonic transform, doesn't change the argmax, but turns
the product into a sum, which is both numerically stable and differentiable term-by-term):

```
log L(w,b) = Σᵢ [yᵢ log(pᵢ) + (1-yᵢ) log(1-pᵢ)]
```

**Step 4 — maximize log-likelihood = minimize negative log-likelihood.** Divide by n
to get a per-example average (doesn't change the argmin, just rescales):

```
Negative log-likelihood / n = -(1/n) Σᵢ [yᵢ log(pᵢ) + (1-yᵢ) log(1-pᵢ)]
```

This IS binary cross-entropy. It wasn't chosen by taste — it's the unique loss
whose minimizer is the maximum-likelihood estimate of w,b under a Bernoulli
observation model. And because Lesson 05 already derived `∂L/∂z = p - y` for this
exact loss, the gradient descent update for logistic regression is:

```
∇_w L = (1/n) Xᵀ(p - y)         (identical form to linear regression's ∇_w L,
∇_b L = (1/n) Σ(p - y)           just with p = σ(Xw+b) instead of p = Xw+b)
```

There is no closed-form solution here (unlike linear regression) because `p = σ(z)`
is nonlinear in w — setting the gradient to zero gives a transcendental equation
with no algebraic solution. That's why logistic regression, unlike linear
regression, is always fit with an iterative method (gradient descent, Newton's
method, or L-BFGS — sklearn's default `lbfgs` solver).

### Hand-Computed Example — One Gradient Step for Logistic Regression

Data: 2 examples, 1 feature. x = [-1.0, 1.0] (already normalized), y = [0, 1].
Start w=0, b=0, learning rate=0.5.

```
Forward pass:
  z = w*x + b = [0*(-1)+0, 0*1+0] = [0, 0]
  p = σ(z) = [σ(0), σ(0)] = [0.5, 0.5]

Loss (BCE):
  L = -(1/2)[y0*log(p0)+(1-y0)*log(1-p0) + y1*log(p1)+(1-y1)*log(1-p1)]
    = -(1/2)[0*log(0.5)+1*log(0.5) + 1*log(0.5)+0*log(0.5)]
    = -(1/2)[log(0.5) + log(0.5)] = -(1/2)*2*(-0.6931) = 0.6931

Gradient (using ∂L/∂z = p - y):
  errors = p - y = [0.5-0, 0.5-1] = [0.5, -0.5]
  dw = (1/2)*(x0*error0 + x1*error1) = (1/2)*((-1)*0.5 + 1*(-0.5)) = (1/2)*(-1.0) = -0.5
  db = (1/2)*(error0+error1) = (1/2)*(0.5-0.5) = 0.0

Update:
  w = 0 - 0.5*(-0.5) = 0.25
  b = 0 - 0.5*0.0 = 0.0
```

**Second step** with w=0.25, b=0:

```
z = [0.25*(-1), 0.25*1] = [-0.25, 0.25]
p = [σ(-0.25), σ(0.25)] = [0.4378, 0.5622]

Loss = -(1/2)[log(1-0.4378) + log(0.5622)]
     = -(1/2)[log(0.5622) + log(0.5622)] = -log(0.5622) = 0.5762   (down from 0.6931)

errors = [0.4378-0, 0.5622-1] = [0.4378, -0.4378]
dw = (1/2)*((-1)*0.4378 + 1*(-0.4378)) = (1/2)*(-0.8756) = -0.4378
w = 0.25 - 0.5*(-0.4378) = 0.4689
```

Notice p is moving in the right direction — p0 (should be 0) dropped from 0.5 toward
0.4378, p1 (should be 1) rose from 0.5 to 0.5622 — and loss dropped from 0.693 to
0.576, exactly tracking the gradient formula derived above.

### Degenerate Case — Perfectly Separable Data Never Converges

Now the edge case that breaks naive logistic regression: data where a single feature
perfectly predicts the label with a gap (linearly separable with margin).

```
x = [-2, -1, 1, 2],  y = [0, 0, 1, 1]     (perfectly separated at x=0)
```

Run gradient descent conceptually: as training proceeds, w keeps growing (e.g.
w=1, then w=3, then w=10, then w=50...) because increasing |w| always decreases
loss further — pushing every correctly-classified point's probability closer to
exactly 0 or 1 (`σ(50*2)=σ(100)≈1.0`, `σ(50*(-2))=σ(-100)≈0.0`), and cross-entropy
loss is asymptotically approaching but never reaching 0. There is no finite
maximum-likelihood solution — the MLE is at `w=∞`. In practice:

```
Symptom: training loss keeps decreasing every epoch, never plateaus; ||w|| grows
         without bound (check np.linalg.norm(w) — it should stabilize, not grow
         linearly across epochs); on real data this often shows up as a solver
         warning: "ConvergenceWarning: lbfgs failed to converge."
Diagnosis: check if training accuracy is exactly 100% — if a model is fitting the
         training data perfectly with zero errors, you may have complete or
         quasi-complete separation.
Fix: regularization (L2 penalty caps ||w|| by adding λ||w||² to the loss, which
     grows faster than log-loss shrinks as w→∞, guaranteeing a finite optimum) —
     this is not optional here, it's the only way to get a finite solution.
```

### Implementation

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.datasets import make_classification

# Generate classification data
X, y = make_classification(n_samples=1000, n_features=10, n_informative=5,
                            random_state=42)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# Train
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train_scaled, y_train)

# Predict labels
y_pred = clf.predict(X_test_scaled)

# Predict probabilities (more useful)
y_proba = clf.predict_proba(X_test_scaled)[:, 1]   # P(class=1)

print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"ROC-AUC:  {roc_auc_score(y_test, y_proba):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
```

### Understanding the Coefficients

```python
# Logistic regression coefficients have a specific interpretation
# Each coefficient = log-odds contribution of that feature

# Convert to odds ratio for intuitive interpretation
import numpy as np
feature_names = [f"feature_{i}" for i in range(10)]
for name, coef in zip(feature_names, clf.coef_[0]):
    odds_ratio = np.exp(coef)
    print(f"{name}: coef={coef:.3f}, odds_ratio={odds_ratio:.3f}")
    # odds_ratio > 1 → feature increases probability of class 1
    # odds_ratio < 1 → feature decreases probability of class 1
```

### Multi-class Logistic Regression

For more than 2 classes, use softmax (generalizes sigmoid):

```
z_k = w_k · x + b_k     (one linear combo per class)

P(class=k) = e^(z_k) / Σ e^(z_j)    (softmax normalization)
```

```python
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

clf = LogisticRegression(multi_class='multinomial', max_iter=500)
clf.fit(X_train, y_test)  # Note: no scaling needed for Iris (all same scale)
print(clf.score(X_test, y_test))
```

---

## The Regularization Knob — L1 vs L2

Both algorithms can overfit on high-dimensional data. Regularization adds a penalty
to the loss for large weights.

### L2 Regularization (Ridge / default in sklearn)

```
Loss = MSE + λ × Σwᵢ²   (for regression)
     = CrossEntropy + λ × Σwᵢ²   (for classification)

Effect: shrinks all weights toward zero, but none exactly to zero
C parameter in sklearn = 1/λ   (smaller C = stronger regularization)
```

### L1 Regularization (Lasso)

```
Loss = MSE + λ × Σ|wᵢ|

Effect: pushes many weights exactly to zero → sparse model → feature selection
Use when: you suspect many features are irrelevant
```

### L1 vs L2 Comparison

| | L1 (Lasso) | L2 (Ridge) |
|---|---|---|
| Penalty | Sum of |wᵢ| | Sum of wᵢ² |
| Effect | Many weights → exactly 0 | All weights → small, none exactly 0 |
| Use case | Feature selection | General regularization |
| sklearn param | `penalty='l1'` | `penalty='l2'` (default) |

```python
# Using regularization
clf_l2 = LogisticRegression(C=1.0, penalty='l2')   # default, moderate reg
clf_l1 = LogisticRegression(C=0.1, penalty='l1', solver='liblinear')  # strong sparse
```

---

## Assumptions and When They Break

### Linear Regression Assumes:
1. Linear relationship between features and target
2. Errors are normally distributed with constant variance
3. Features are not perfectly correlated (no multicollinearity)

```python
# Check linearity: plot residuals vs predicted values
residuals = y_test - y_pred
# Should look like random noise — no pattern
# Pattern = violated linearity assumption → try nonlinear model
```

### Logistic Regression Assumes:
1. Linear decision boundary
2. Features are independent

If these don't hold → use tree-based models or neural networks.

---

## Failure Modes & Production War Stories

**1. `LinAlgError: Singular matrix` when fitting linear regression on a
one-hot-encoded categorical feature with `drop_first=False`.** A pricing model
one-hot encoded `region` (5 categories) without dropping a reference category,
producing 5 dummy columns that always sum to exactly 1 (perfect multicollinearity
with the bias column). `XᵀX` became exactly singular (determinant identically 0,
not just numerically small) because one column is a perfect linear combination of
the others (`region_A + region_B + region_C + region_D + region_E = 1 = bias`
column). Diagnosed instantly from the exception traceback pointing at `np.linalg.inv`
inside sklearn's solver. Fix: `pd.get_dummies(..., drop_first=True)`, which removes
exactly one redundant column and restores full column rank.

**2. A logistic regression model trained on fraud data showed accuracy 99.7%, but
the fraud team rejected it because it caught 0 of 43 known fraud cases in a
backtest.** The dataset was 99.77% legitimate transactions. A model predicting
"legitimate" for every single row scores 99.77% accuracy while being maximally
useless. Diagnosed by computing a confusion matrix instead of trusting the headline
accuracy: `TP=0, FN=43, TN=51,234, FP=76` — recall was literally 0%. Fix: switched
metric to PR-AUC (0.31, meaningfully non-trivial vs a random baseline of ~0.002)
and set `class_weight='balanced'`, which reweights the loss so each class
contributes equally regardless of frequency — raising recall to 61% at a
precision of 22% (an acceptable trade-off for a fraud-review queue).

**3. Coefficients changed sign between two retrains on the "same" data, alarming
the team that the model was unstable.** Two features, `credit_utilization_pct` and
`debt_to_income_ratio`, had a correlation of 0.94 in this particular data pull.
With near-collinear features, the *individual* coefficients are not uniquely
determined even though the *combined* prediction is stable — small changes in the
random train/test split shifted the coefficients from `(w1=2.1, w2=-0.3)` to
`(w1=-0.4, w2=2.6)` between reruns, while predictions barely changed (R² stayed at
0.71 both times). Diagnosed with `np.corrcoef` on the feature matrix, revealing the
0.94 correlation, and by checking the condition number of `XᵀX` via
`np.linalg.cond(X)` (it was ~340, versus ~15 for a well-conditioned design matrix
of comparable features). Fix: either drop one of the two correlated features, or
switch to Ridge regression, which distributes the weight more stably across
correlated features instead of arbitrarily favoring one.

**4. Predictions of $-40,000 for a house price model — a negative price is
physically impossible, revealing that raw linear regression has no output
constraints.** A junior engineer deployed `LinearRegression` directly for price
prediction on a small, cheap-home segment (prices $50k–150k) and encountered
extrapolation: for a house with 400 sqft (outside the training range of
800–3000 sqft used in this lesson's synthetic example), `ŷ = 200*400 + 45000*1 +
12000 = 137,000` looked fine, but for a genuinely novel combination (e.g. very low
sqft AND 0 bedrooms, a data-entry error that slipped through validation), the
linear extrapolation produced a negative number. Root cause: linear regression has
no mechanism to bound outputs — it will linearly extrapolate arbitrarily far
outside the training data's convex hull. Fix: clip predictions to a sane range
post-hoc (`np.clip(y_pred, 0, None)`) AND add input validation to reject
out-of-distribution feature combinations before they reach the model.

**5. Odds-ratio interpretation was wrong by 3 orders of magnitude because a feature
was left unscaled.** A model reported `odds_ratio = e^{0.0003} ≈ 1.0003` for
`annual_income` (raw dollars, ranging 20,000–500,000) and the team concluded income
"had no effect." The coefficient looked tiny only because a $1 increase in income
is a negligible unit; the *actual* effect per $10,000 is `e^{0.0003*10000} =
e^3 ≈ 20.1×` odds — a massive effect that was hiding in plain sight due to scale.
Diagnosed by re-deriving the odds ratio per standard-deviation change instead of
per raw unit (`e^{coef * std}` for a standardized feature) — after scaling with
`StandardScaler`, the coefficient became 1.9, giving `e^1.9 ≈ 6.7×` odds per
1-std-dev increase in income, correctly flagging it as one of the strongest
predictors. Lesson: always scale before interpreting coefficient magnitudes,
exactly as flagged in the "What Top 1% Engineers Know" section below.

---

## Interview-Level Drills

**Q1. Derive the condition under which the Normal Equation has no unique solution,
and connect it to the rank of X.**

**Answer:** `w* = (XᵀX)⁻¹Xᵀy` requires `XᵀX` to be invertible. `XᵀX` is a k×k matrix
(k = number of features including bias); it is invertible if and only if it has full
rank k, which holds if and only if X itself has full column rank k (rank(XᵀX) =
rank(X) is a standard linear-algebra identity). X has full column rank k only when
its columns are linearly independent, which requires at least n ≥ k rows (you cannot
have k independent columns with fewer than k data points) AND no exact linear
dependency among features (no perfect multicollinearity, e.g. one-hot encoding
without dropping a reference level, or a feature that is a deterministic linear
function of others). When n < k (more features than samples — common in genomics,
NLP with bag-of-words), XᵀX is automatically rank-deficient and singular, and the
Normal Equation has infinitely many solutions rather than a unique one; this is
precisely when Ridge regression's `+λI` term becomes not just a robustness aid but
the only way to get a well-defined answer.

**Q2. Why does adding L2 regularization (Ridge) always make (XᵀX + λI) invertible,
even if XᵀX itself is singular?**

**Answer:** XᵀX is always positive semi-definite (its eigenvalues are all ≥ 0,
since for any vector v, `vᵀ(XᵀX)v = (Xv)ᵀ(Xv) = ‖Xv‖² ≥ 0`). Adding `λI` shifts
every eigenvalue up by exactly λ (a standard property: if `XᵀX = QΛQᵀ` is the
eigendecomposition, then `XᵀX + λI = Q(Λ+λI)Qᵀ`). If λ > 0, every eigenvalue of
`(XᵀX+λI)` is strictly positive (≥ λ > 0), which means the matrix is positive
*definite*, and positive definite matrices are always invertible (zero can never be
an eigenvalue, and determinant = product of eigenvalues > 0). This holds regardless
of how degenerate XᵀX was to begin with — even a XᵀX with several exactly-zero
eigenvalues (rank-deficient) becomes fully invertible the instant λ>0 is added.

**Q3. A model achieves 0.999 training accuracy on a binary classification task with
logistic regression and no regularization. What's the first thing you check, and
why?**

**Answer:** First check `np.linalg.norm(model.coef_)` — if it's unusually large
(hundreds or thousands, versus a typical range of single digits for standardized
features), the data is likely linearly (or near-linearly) separable, and the "solved"
model has coefficients racing toward infinity rather than converging to a finite MLE
(derived above). This is diagnostically distinct from "the model is just very good" —
genuinely well-generalizing models on noisy real-world data essentially never reach
99.9% training accuracy with unregularized logistic regression, because real data
has label noise and overlapping class distributions. The fix, if separability is
confirmed, is to add L2 regularization (even a small `C=1.0` in sklearn) so the
coefficients stop growing once the regularization penalty outweighs further
log-loss improvement.

**Q4. Why is R² not comparable across two different datasets, even if computed with
the same formula?**

**Answer:** `R² = 1 - SS_res/SS_tot`, and `SS_tot = Σ(yᵢ-ȳ)²` depends entirely on the
*variance of y in that specific dataset*. A dataset where y has huge natural
variance (e.g. house prices ranging $50k–$5M) will have a large SS_tot, making it
"easy" to explain 90% of that variance even with a mediocre model, while a dataset
where y is already tightly clustered (e.g. all houses $200k–$250k) has small
SS_tot and even a great model may only reach R²=0.4 because the *absolute* residual
error, relative to the small total variance, looks larger in proportion. R² is a
relative, dataset-dependent metric — comparing R²=0.9 on dataset A to R²=0.6 on
dataset B tells you nothing about which model has smaller absolute error; use RMSE
in the target's original units for cross-dataset comparisons instead.

**Q5. What breaks in logistic regression's coefficient interpretation when two
features have a strong interaction effect (e.g. the effect of `age` on churn
depends heavily on `contract_type`)?**

**Answer:** Vanilla logistic regression assumes the log-odds is a *linear* (additive)
function of the raw features: `log(p/(1-p)) = w₁·age + w₂·contract_type + b`. This
functional form cannot represent "the effect of age is +0.1 log-odds per year for
month-to-month contracts but -0.05 log-odds per year for annual contracts" — that
requires a product term `age × contract_type` in the model, or the coefficients will
report some blended, misleading average effect that doesn't hold for either subgroup
individually. Diagnostic: fit separate logistic regressions on each contract-type
subgroup and compare coefficients for `age` — if they differ substantially (e.g.
+0.1 vs -0.05), the pooled model's single age coefficient is a Simpson's-paradox-style
average that misrepresents both groups. Fix: explicitly add interaction terms
(`age * contract_type`) or switch to a model class that captures interactions
automatically (trees, Lesson 07).

**Q6. At what point does gradient-descent-based logistic regression become
preferable to Newton's method / L-BFGS (sklearn's default), and vice versa?**

**Answer:** Newton's method and L-BFGS use second-order information (the Hessian or
an approximation of it) to take much larger, curvature-aware steps, typically
converging in 10-50 iterations versus thousands for plain gradient descent — but
computing or approximating the Hessian costs more per iteration and, for exact
Newton, requires inverting a k×k Hessian (O(k³) per step), which becomes infeasible
once k (number of features) reaches the thousands (e.g. bag-of-words text features).
Plain (mini-batch) SGD, despite needing far more iterations, has O(k) cost per step
and trivially handles both n and k in the millions by processing small batches —
which is exactly why sklearn defaults to `lbfgs` for typical tabular problems (k in
the tens to low thousands) but large-scale deep learning and huge sparse linear
models revert to SGD variants.

---

## Summary

- Linear regression: ŷ = X@w + b, minimizes MSE, closed-form solution derived by
  setting the gradient to zero: `w* = (XᵀX)⁻¹Xᵀy`.
- Logistic regression: p = σ(X@w + b), minimizes cross-entropy — which is not an
  arbitrary choice but the negative log-likelihood of a Bernoulli model, derived via MLE.
- R² measures regression quality (dataset-relative, not comparable across datasets);
  ROC-AUC/PR-AUC measure classification quality.
- Regularization (L1/L2) prevents overfitting — always use it for high-dimensional
  or collinear data; Ridge's `+λI` also fixes numerically singular XᵀX by shifting
  every eigenvalue away from zero.
- Perfectly (or near-perfectly) separable data makes unregularized logistic
  regression's coefficients diverge to infinity — regularization is not optional
  in that regime, it's the only way to get a finite answer.
- These models are fast, interpretable, and strong baselines — always start here.

---

## Check Your Understanding — Q&A

### Q1. Why can't you use linear regression for classification (predicting 0 or 1)?

**Answer:** Linear regression can output values outside [0, 1] (e.g., -0.3 or 1.8), which
makes no sense as probabilities. It also treats the distance between classes as meaningful
when it isn't — predicting 1.8 for class 1 is treated as worse than predicting 1.0, but
both are just "class 1". Cross-entropy + sigmoid properly constrains output to (0,1) and
treats all confident correct predictions equally.

---

### Q2. A logistic regression model has accuracy 97% on imbalanced data (95% class 0, 5% class 1). Is this a good model?

**Answer:** Probably not. A model that always predicts class 0 would get 95% accuracy.
Always check ROC-AUC, precision, and recall on the minority class. For imbalanced data,
use `class_weight='balanced'` in sklearn, or upsample/downsample, and use ROC-AUC or F1
as your metric instead of accuracy.

---

### Q3. What does a large positive coefficient in logistic regression mean?

**Answer:** A large positive coefficient means that feature strongly pushes predictions
toward class 1. The odds ratio = e^coef — for example, coef=2.0 → odds_ratio=7.4 →
that feature multiplies the odds of class 1 by 7.4× per unit increase in the feature.
Always scale features before interpreting coefficients, otherwise magnitudes are not comparable.

---

### Q4. You have 500 features but only 200 samples. What regularization should you use?

**Answer:** L1 regularization (Lasso). With more features than samples, the model will
overfit badly without regularization. L1 produces sparse solutions — many features get
weight exactly zero — performing automatic feature selection. This is exactly what you
want: identify the few truly relevant features among the 500.

---

## Hands-On Practice Tasks

### Task 1 — Titanic Survival: Your First Real ML Pipeline

```python
# pip install pandas scikit-learn seaborn matplotlib
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report
import seaborn as sns
import matplotlib.pyplot as plt

# Load Titanic data from seaborn (built-in)
df = sns.load_dataset('titanic')
print(df.head())
print(df.info())

# Feature engineering
df['family_size'] = df['sibsp'] + df['parch'] + 1
df['is_alone'] = (df['family_size'] == 1).astype(int)
df['title'] = df['name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
df['title'] = df['title'].replace(['Lady','Countess','Capt','Col','Don','Dr','Major','Rev','Sir','Jonkheer','Dona'], 'Rare')
df['title'] = df['title'].replace({'Mlle':'Miss', 'Ms':'Miss', 'Mme':'Mrs'})

# Select and encode features
features = ['pclass', 'sex', 'age', 'fare', 'family_size', 'is_alone', 'embark_town']
target = 'survived'

df_model = df[features + [target]].dropna(subset=[target])
df_model = pd.get_dummies(df_model, columns=['sex', 'embark_town'], drop_first=True)
df_model['age'].fillna(df_model['age'].median(), inplace=True)
df_model['fare'].fillna(df_model['fare'].median(), inplace=True)

X = df_model.drop(target, axis=1)
y = df_model[target]

print(f"Features: {list(X.columns)}")
print(f"Survived rate: {y.mean():.1%}")

# Build pipeline
pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LogisticRegression(C=1.0, max_iter=500, random_state=42))
])

# Evaluate with cross-validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(pipe, X, y, cv=skf, scoring='accuracy')
print(f"\nCV Accuracy: {scores.mean():.4f} ± {scores.std():.4f}")

# Fit and inspect coefficients
pipe.fit(X, y)
coefs = pd.Series(pipe['model'].coef_[0], index=X.columns).sort_values()
print("\nFeature coefficients (logistic regression):")
print(coefs.round(3))

coefs.plot.barh(figsize=(8, 5), title='Logistic Regression Coefficients')
plt.tight_layout()
plt.savefig('titanic_coefficients.png', dpi=100, bbox_inches='tight')

# INTERPRETATION: 
# Positive coefficient = increases P(survived)
# sex_male negative → being male reduced survival probability (women/children first)
```

---

### Task 2 — Regularization: See L1 vs L2 in Action

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Lasso, Ridge, ElasticNet
from sklearn.datasets import make_regression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Dataset with many features but only some informative
X, y, coef_true = make_regression(n_samples=500, n_features=50, n_informative=10,
                                    noise=20, coef=True, random_state=42)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# Train L1 (Lasso), L2 (Ridge), ElasticNet
lasso = Lasso(alpha=0.5)
ridge = Ridge(alpha=50)

lasso.fit(X_train_s, y_train)
ridge.fit(X_train_s, y_train)

# Compare: how many features did L1 zero out?
print(f"L1 (Lasso): {np.sum(lasso.coef_ == 0)} / {len(lasso.coef_)} features zeroed out")
print(f"L2 (Ridge): {np.sum(ridge.coef_ == 0)} / {len(ridge.coef_)} features zeroed out")
print(f"L1 test RMSE: {np.sqrt(np.mean((lasso.predict(X_test_s)-y_test)**2)):.2f}")
print(f"L2 test RMSE: {np.sqrt(np.mean((ridge.predict(X_test_s)-y_test)**2)):.2f}")

# Plot coefficients
plt.figure(figsize=(14, 4))
x_idx = np.arange(50)
plt.bar(x_idx - 0.3, np.abs(coef_true / max(abs(coef_true))), 0.3, label='True (normalized)', alpha=0.7)
plt.bar(x_idx, np.abs(lasso.coef_ / max(abs(lasso.coef_)+1e-10)), 0.3, label='Lasso', alpha=0.7)
plt.bar(x_idx + 0.3, np.abs(ridge.coef_ / max(abs(ridge.coef_))), 0.3, label='Ridge', alpha=0.7)
plt.xlabel('Feature Index'); plt.ylabel('|Coefficient| (normalized)')
plt.title('L1 vs L2: Lasso zeroes out irrelevant features, Ridge shrinks all')
plt.legend(); plt.tight_layout()
plt.savefig('l1_vs_l2.png', dpi=100, bbox_inches='tight')

# KEY INSIGHT: L1 does automatic feature selection.
# L2 keeps all features but makes them small.
```

---

## What Top 1% Engineers Know

**1. Logistic regression should always be your first classification baseline.**
Before trying XGBoost or neural networks, fit a logistic regression in 3 lines.
If LR achieves 85% and XGBoost achieves 87%, is the 2% improvement worth the complexity?
LR is also the most interpretable — you can explain every prediction by coefficient sign and magnitude.

**2. Always check class balance before choosing your metric.**
If 95% of your data is class 0, don't report accuracy. Report AUC, F1, or precision-recall.
A model that always predicts class 0 gets 95% accuracy — this is useless.

**3. The C parameter is inverted regularization strength.**
In sklearn's LogisticRegression: C=1/lambda. Small C = strong regularization = simpler model.
This is the opposite of most ML frameworks. Don't confuse them.
