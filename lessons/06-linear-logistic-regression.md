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

## Summary

- Linear regression: ŷ = X@w + b, minimizes MSE, closed-form solution
- Logistic regression: p = σ(X@w + b), minimizes cross-entropy, uses gradient descent
- R² measures regression quality; ROC-AUC measures classification quality
- Regularization (L1/L2) prevents overfitting — always use it for high-dimensional data
- These models are fast, interpretable, and strong baselines — always start here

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
