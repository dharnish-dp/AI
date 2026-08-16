# Lesson 11 — Feature Engineering: The Most Valuable Skill in ML

## Goal
Learn to transform raw data into features that make models dramatically better.
Feature engineering is what separates top ML practitioners from average ones —
it's where the real improvement happens, not from trying more algorithms.

## Prerequisites
Lesson 10 — Model Evaluation

## After This Lesson You Will Be Able To
- Handle missing values, categorical variables, and outliers correctly
- Create new features that capture domain knowledge
- Scale and transform features for different model types
- Build a full feature engineering pipeline using sklearn

---

## Why Features Matter More Than Algorithms

```
Typical performance gain:
  Algorithm upgrade (LR → RF):    +5% accuracy
  Feature engineering (good):     +20% accuracy

Better data > better algorithms.
A great feature with a simple model often beats
a bad feature set with a complex model.
```

The famous Netflix Prize was won by feature engineering, not by inventing new algorithms.

---

## Handling Missing Values

Missing data is universal in real datasets. Never ignore it.

### Check What's Missing

```python
import pandas as pd
import numpy as np

df = pd.read_csv('data.csv')

# See missing values per column
missing = df.isnull().sum()
missing_pct = missing / len(df) * 100
print(missing_pct[missing_pct > 0].sort_values(ascending=False))

# > 50% missing → usually drop the column
# < 5% missing  → safe to impute
# 5–50% missing → impute, but add a "was_missing" indicator
```

### Strategies

```python
from sklearn.impute import SimpleImputer, KNNImputer

# Numerical: fill with mean or median
num_imputer_mean   = SimpleImputer(strategy='mean')
num_imputer_median = SimpleImputer(strategy='median')  # robust to outliers

# Categorical: fill with mode or constant
cat_imputer = SimpleImputer(strategy='most_frequent')
cat_imputer_const = SimpleImputer(strategy='constant', fill_value='Unknown')

# KNN imputer: fill with average of K nearest neighbors (usually best)
knn_imputer = KNNImputer(n_neighbors=5)

# ALWAYS add a missingness indicator for columns with >5% missing
df['age_was_missing'] = df['age'].isnull().astype(int)
# Now the model can learn: "missing age correlates with Y"
```

### When to Use Each

| Situation | Strategy |
|---|---|
| Numerical, missing at random | Mean imputation |
| Numerical, skewed or outliers | Median imputation |
| Categorical | Mode or 'Unknown' |
| Data has patterns (related columns) | KNN imputer |
| >50% missing | Drop the column |
| Target correlates with missingness | Add missingness indicator |

---

## Encoding Categorical Variables

Models take numbers, not strings. You must encode categories.

### One-Hot Encoding (OHE)

```python
# Color: Red, Green, Blue → 3 binary columns
pd.get_dummies(df['color'], prefix='color')
# color_Red  color_Green  color_Blue
#   1           0           0          ← Red
#   0           1           0          ← Green
#   0           0           1          ← Blue

# sklearn
from sklearn.preprocessing import OneHotEncoder
ohe = OneHotEncoder(sparse=False, handle_unknown='ignore')
encoded = ohe.fit_transform(df[['color', 'size']])

# USE: low-cardinality categories (< ~20 unique values), tree models, linear models
# AVOID: high-cardinality (1000+ unique values) → too many columns
```

### Ordinal Encoding

```python
from sklearn.preprocessing import OrdinalEncoder

# For ordered categories: Low < Medium < High
oe = OrdinalEncoder(categories=[['Low', 'Medium', 'High']])
df['quality_encoded'] = oe.fit_transform(df[['quality']])
# Low=0, Medium=1, High=2

# USE: when order matters (education level, satisfaction rating)
# AVOID: when there's no meaningful order (city names, colors)
```

### Target Encoding (for high cardinality)

```python
# Replace each category with the mean target value for that category
# City: New York → mean price in NYC, Paris → mean price in Paris

# Safe implementation with cross-validation to prevent leakage:
from category_encoders import TargetEncoder
te = TargetEncoder(cols=['city'])
X_encoded = te.fit_transform(X, y)

# USE: high-cardinality categories (zip codes, product IDs, user IDs)
# DANGER: data leakage if not done with CV. Use sklearn's TargetEncoder (v1.3+).
```

### Deriving Smoothed Target Encoding From First Principles

The naive target encoding `mean(y | category=c)` is dangerous for rare categories.
If a city has only 2 rows and both happened to churn, naive encoding says
"this city → 100% churn," which is almost certainly noise, not signal.

The fix is a Bayesian shrinkage estimate — pull small-sample category means toward
the global mean, with the pull strength inversely proportional to sample size.
Derive it as a weighted average of two beliefs: the category's own mean and your
prior belief (the global mean), weighted by how much evidence you have:

```
Let:
  n_c    = number of rows in category c
  ȳ_c    = mean of y within category c   (the "local" evidence)
  ȳ      = global mean of y over all rows  (the "prior")
  m      = smoothing parameter (an equivalent number of "pseudo-observations" of the prior)

We want an estimator that behaves like:
  n_c → ∞  ⟹  encoded value → ȳ_c        (trust the data fully)
  n_c → 0  ⟹  encoded value → ȳ          (fall back to the prior)

This is exactly what you get from a weighted average with weight n_c on the local
mean and weight m on the prior mean:

  encoded(c) = (n_c × ȳ_c + m × ȳ) / (n_c + m)

Proof this satisfies both limits:
  n_c → ∞:  (n_c×ȳ_c + m×ȳ)/(n_c+m) → (n_c×ȳ_c)/(n_c) = ȳ_c   ✓
  n_c → 0:  (0×ȳ_c + m×ȳ)/(0+m)     = ȳ                        ✓
```

**Worked numerical example.** Global churn rate ȳ = 0.20 (20% of all customers churn).
Smoothing parameter m = 10 (treat the prior as "worth" 10 pseudo-customers).

```
City A: n_c = 500 customers, ȳ_c = 0.35 (35% churned)
  encoded(A) = (500×0.35 + 10×0.20) / (500+10)
             = (175.0 + 2.0) / 510
             = 177.0 / 510 = 0.3471
  → barely pulled from 0.35 to 0.347 — tons of evidence, trust the data

City B: n_c = 3 customers, ȳ_c = 1.00 (all 3 churned)
  encoded(B) = (3×1.00 + 10×0.20) / (3+10)
             = (3.0 + 2.0) / 13
             = 5.0 / 13 = 0.3846
  → pulled hard from 1.00 down to 0.385 — 3 data points can't override the prior

Compare to naive target encoding (no smoothing):
  City A naive = 0.35   (same, enough data)
  City B naive = 1.00   (dangerously overconfident — the model would learn
                          "City B customers always churn" from 3 noisy rows)
```

This shrinkage formula is the same mathematical object as Laplace smoothing in
Naive Bayes and the same idea behind empirical Bayes — pull a noisy small-sample
estimate toward a stable prior, proportional to how little evidence you have.

---

## Comparing Scalers on Data With a Real Outlier — A Harder Case

The earlier StandardScaler example used clean data. Now break it with one outlier,
which is the case that actually bites in production.

```
Raw column "income":  [42000, 45000, 48000, 51000, 980000]
                                                    ^^^^^^ data entry error (extra zero)

StandardScaler (mean, std):
  mean = (42000+45000+48000+51000+980000)/5 = 1,166,000/5 = 233,200
  variance = mean of (x - mean)²:
    (42000-233200)² = (-191200)² = 36,557,440,000
    (45000-233200)² = (-188200)² = 35,419,240,000
    (48000-233200)² = (-185200)² = 34,299,040,000
    (51000-233200)² = (-182200)² = 33,196,840,000
    (980000-233200)² = (746800)² = 557,710,240,000
  sum = 697,182,800,000 → variance = 139,436,560,000 → std ≈ 373,412

  scaled = (x - 233200) / 373412:
    42000  → -0.512
    45000  → -0.504
    48000  → -0.496
    51000  → -0.488
    980000 → +2.000

RESULT: the four legitimate values are all squeezed into [-0.512, -0.488] — a
range of only 0.024 — while the one bad row eats the entire dynamic range.
Any model trained on this scaling effectively cannot distinguish between the
four real incomes at all.

RobustScaler (median, IQR) on the SAME data:
  sorted: [42000, 45000, 48000, 51000, 980000]
  median = 48000
  Q1 (25th pct) ≈ 45000,  Q3 (75th pct) ≈ 51000
  IQR = 51000 - 45000 = 6000

  scaled = (x - median) / IQR:
    42000  → (42000-48000)/6000  = -1.000
    45000  → (45000-48000)/6000  = -0.500
    48000  → (48000-48000)/6000  =  0.000
    51000  → (51000-48000)/6000  =  0.500
    980000 → (980000-48000)/6000 = 155.33   (still huge, but doesn't distort the others)

RESULT: the four legitimate incomes now span [-1.0, 0.5] — the full working
range is preserved. The outlier is still visibly extreme (that's correct — it
IS extreme) but it no longer destroys every other value's scale.
```

**The mechanism, stated precisely:** StandardScaler's mean and std are both
non-robust statistics — a single point can shift the mean by an unbounded amount
and inflate the std by an unbounded amount (breakdown point of 0%). Median and
IQR have a breakdown point of 25–50%: up to a quarter of the data can be
arbitrarily corrupted before the statistic itself becomes unreliable.

---

## Numerical Feature Transformations

### Scaling — Required for Distance/Gradient-Based Models

```python
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

# StandardScaler: mean=0, std=1 (most common)
# USE: gradient descent (linear models, neural networks, SVMs)
scaler = StandardScaler()

# MinMaxScaler: [0, 1] range
# USE: when you need bounded range (e.g., neural network output layer)
scaler = MinMaxScaler()

# RobustScaler: uses median and IQR instead of mean and std
# USE: when you have outliers that distort StandardScaler
scaler = RobustScaler()

# Remember: fit on TRAINING data only, transform both train and test!
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)
```

**Tree-based models (RF, XGBoost) do NOT need scaling — they split on thresholds.**
**Linear models, KNN, SVMs, neural networks DO need scaling.**

### Watch StandardScaler Do Exactly What Lesson 04 Described

This is the z-score from Lesson 04's probability/statistics lesson, applied
column by column. Nothing new — just the same `(x - mean) / std` formula,
run once per feature so every column ends up on equal footing.

```
Raw column "sqft":     [1500, 1800, 2200, 900, 1200]
  mean = 1520.0    std = 453.4   (computed exactly like Lesson 04's variance section)

Raw column "bedrooms":  [3, 4, 5, 2, 2]
  mean = 3.2        std = 1.166

After (x - mean) / std, EVERY column has mean≈0, std≈1:
  sqft_scaled:      [-0.044, 0.618, 1.500, -1.368, -0.706]
  bedrooms_scaled:  [-0.172, 0.686, 1.544, -1.029, -1.029]
```

**Why this mattered before you even touch the model:** before scaling, "sqft"
has values in the thousands and "bedrooms" has values under 10 — a linear model's
gradient descent would take huge steps in the sqft direction and tiny steps in the
bedrooms direction (exactly the "elongated bowl" problem from Lesson 03's learning-rate
section). After scaling, both features contribute on the same numeric footing, and a
single learning rate works well for both.

```python
import numpy as np
sqft = np.array([1500, 1800, 2200, 900, 1200])
print((sqft - sqft.mean()) / sqft.std())   # [-0.044, 0.618, 1.500, -1.368, -0.706] — matches StandardScaler exactly
```

### Log Transformation — For Skewed Features

```python
# Income, house price, population are heavily right-skewed:
#   Most values are low, a few values are very high
#   → gradient descent has trouble with this distribution

df['log_price']  = np.log1p(df['price'])   # log(1+x) handles zeros
df['log_income'] = np.log1p(df['income'])

# After log transform: distribution is more Gaussian → models perform better
```

### Polynomial Features

```python
from sklearn.preprocessing import PolynomialFeatures

# Create x², x³, x₁×x₂ (interaction terms) automatically
poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X)
# Lets linear models capture nonlinear relationships
# Warning: blows up feature count (d features → O(d²) with degree=2)
```

---

## Creating New Features — Domain Knowledge

This is where you add value that algorithms can't find automatically.

### Date/Time Features

```python
df['timestamp'] = pd.to_datetime(df['timestamp'])

df['hour']         = df['timestamp'].dt.hour
df['day_of_week']  = df['timestamp'].dt.dayofweek  # 0=Mon, 6=Sun
df['month']        = df['timestamp'].dt.month
df['is_weekend']   = df['timestamp'].dt.dayofweek.isin([5, 6]).astype(int)
df['is_business_hours'] = df['hour'].between(9, 17).astype(int)
df['days_since_signup']  = (pd.Timestamp.now() - df['signup_date']).dt.days
```

### Interaction Features

```python
# Price per square foot is more predictive than price alone
df['price_per_sqft'] = df['price'] / df['sqft']

# Body mass index is more useful than height + weight separately
df['bmi'] = df['weight'] / (df['height'] ** 2)

# Ratio features often capture more signal than raw values
df['debt_to_income'] = df['debt'] / df['income']
df['rooms_per_floor'] = df['rooms'] / df['floors']
```

### Aggregation Features

```python
# Customer behavior: statistics over past transactions
customer_stats = transactions.groupby('customer_id').agg(
    n_transactions=('amount', 'count'),
    total_spent=('amount', 'sum'),
    avg_transaction=('amount', 'mean'),
    max_transaction=('amount', 'max'),
    days_since_last=('date', lambda x: (pd.Timestamp.now() - x.max()).days)
).reset_index()

df = df.merge(customer_stats, on='customer_id', how='left')
```

### Text Features

```python
# Length features (simple but often useful)
df['title_length']    = df['title'].str.len()
df['word_count']      = df['description'].str.split().str.len()
df['has_exclamation'] = df['text'].str.contains('!').astype(int)
df['caps_ratio']      = df['text'].str.count('[A-Z]') / df['text'].str.len()
```

---

## The sklearn Pipeline — Preventing Leakage

Always wrap your preprocessing in a Pipeline:

```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

# Separate numeric and categorical columns
numeric_features     = ['age', 'income', 'tenure']
categorical_features = ['job', 'marital', 'education']

# Define transformations per column type
numeric_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
])

categorical_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
    ('encoder', OneHotEncoder(handle_unknown='ignore')),
])

# Combine
preprocessor = ColumnTransformer([
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features),
])

# Full pipeline: preprocessing + model
full_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=100)),
])

# fit_transform + train in one call — no leakage possible
full_pipeline.fit(X_train, y_train)
predictions = full_pipeline.predict(X_test)
score = full_pipeline.score(X_test, y_test)
```

The Pipeline ensures: scaler, encoder, imputer are ALWAYS fitted on training data only,
even inside cross_val_score. This is the only safe way to do preprocessing.

---

## Feature Selection — Dropping What Doesn't Help

More features ≠ better model. Irrelevant features add noise.

```python
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.feature_selection import RFECV

# Filter: select K features by statistical test
selector_f   = SelectKBest(f_classif, k=20)   # ANOVA F-test
selector_mi  = SelectKBest(mutual_info_classif, k=20)  # Mutual information

# Wrapper: use model's feature importances (recursive feature elimination)
rfe = RFECV(RandomForestClassifier(n_estimators=50), cv=5, scoring='roc_auc')
rfe.fit(X_train_scaled, y_train)
X_selected = rfe.transform(X_train_scaled)
print(f"Optimal features: {rfe.n_features_}")
print(f"Selected: {np.array(feature_names)[rfe.support_]}")
```

### Computing an ANOVA F-statistic By Hand — What `SelectKBest(f_classif)` Actually Does

`f_classif` ranks features by the ratio of between-class variance to within-class
variance. Work a tiny example: a binary feature `x` (say, "num_logins_last_week") with
two classes (churned=0, churned=1), 3 samples each.

```
Class 0 (not churned): x = [8, 10, 12]   → mean₀ = 10.0
Class 1 (churned):     x = [2, 3, 4]     → mean₁ = 3.0
Overall mean (all 6):  x̄ = (8+10+12+2+3+4)/6 = 39/6 = 6.5

BETWEEN-class sum of squares (SSB): how far each class mean is from the grand mean,
weighted by group size:
  SSB = n₀(mean₀-x̄)² + n₁(mean₁-x̄)²
      = 3×(10.0-6.5)² + 3×(3.0-6.5)²
      = 3×12.25 + 3×12.25 = 36.75 + 36.75 = 73.5

WITHIN-class sum of squares (SSW): variance of each point around its OWN class mean:
  Class 0: (8-10)²+(10-10)²+(12-10)² = 4+0+4 = 8
  Class 1: (2-3)²+(3-3)²+(4-3)²      = 1+0+1 = 2
  SSW = 8 + 2 = 10

F-statistic = (SSB / (k-1)) / (SSW / (n-k))     k=2 classes, n=6 samples
            = (73.5 / 1) / (10 / 4)
            = 73.5 / 2.5 = 29.4
```

An F-statistic of 29.4 is large — it says the between-class separation (73.5) is
nearly 30x the within-class noise (2.5 per degree of freedom), so this feature is a
strong discriminator, and `SelectKBest` would rank it highly. Compare mentally to a
useless feature where class means are nearly identical: SSB would be near 0, F would
be near 0, and `SelectKBest` would correctly rank it near the bottom — this is the
entire mechanism behind the "ANOVA F-test" filter method, not a black box.

---

## Summary

- Missing values: impute with median/mode, always add missingness indicator
- Categorical: OHE for low cardinality, target encoding for high cardinality
- Scaling: required for linear/NN/SVM models; not needed for tree models
- Log transformation: fixes skewed numerical features
- New features: date parts, ratios, interactions, aggregations — use domain knowledge
- Always use sklearn Pipeline — prevents data leakage in cross-validation

---

## Check Your Understanding — Q&A

### Q1. You have a "zip_code" feature with 10,000 unique values. How do you encode it?

**Answer:** One-hot encoding would create 10,000 binary columns — way too sparse.
Use target encoding: replace each zip code with the mean target value for that zip code
(e.g., mean house price in that area). Critical: use cross-validated target encoding
to avoid leakage. Alternatively, map zip codes to higher-level regions (city, state)
to reduce cardinality, or use embeddings if using a neural network.

---

### Q2. You scale your data with StandardScaler then split into train/test. What went wrong?

**Answer:** Data leakage. You computed the mean and std using ALL data including the test set.
The scaler "knows" information from the test set (its mean, its std). When evaluating
on the test set, you're using preprocessing parameters that were influenced by test data.
In production, you won't have test data. Fix: split first, then fit scaler on train only.

---

### Q3. A feature "days_since_last_login" has 200 missing values (20% of data). What should you do?

**Answer:** Two steps: (1) Add a new binary feature "login_date_was_missing" = 1 for those
200 rows, 0 for others. (2) Impute the missing values (median works well for days-based
features). The missingness indicator allows the model to learn that "never logged in"
is different from "logged in recently" — the missing value might mean the user never
activated, which is itself an important signal.

---

### Q4. You're building a model to predict credit default. You have a feature "loan_status" that directly reveals the outcome. What should you do?

**Answer:** Drop it — this is target leakage. If loan_status reveals that the loan
defaulted, including it in features means the model "cheats" during training and
learns to use a feature that won't exist at prediction time (you predict default
before you know the loan status). Feature leakage produces models that look perfect
in evaluation but fail completely in production. Always check: "would I know this
feature value at the time I'm making the prediction?"

---

## Failure Modes & Production War Stories

**1. Target encoding leaked the label through K-fold CV boundaries (AUC 0.94 in CV, 0.61 in prod).**
Root cause: the team computed target encoding once on the full training set, THEN ran
`cross_val_score`. Every fold's "validation" rows had already influenced the encoding
that the model saw during that fold's training — the encoding for a rare category with
n_c=4 was computed using all 4 rows including the ones in the validation fold, so the
validation mean leaked directly into the feature. Diagnosis: CV AUC of 0.94 with only
logistic regression on tabular data was a red flag (too good for the model complexity).
Fix: compute target encoding INSIDE each CV fold using only that fold's training rows
(sklearn's `TargetEncoder` with `cv` parameter does this correctly by default since 1.3).
Production AUC dropped to a realistic 0.61 after the fix — a 33-point gap between the
leaky and honest numbers.

**2. RobustScaler silently changed model rankings after a schema migration added a units bug.**
A sensor pipeline switched from reporting `pressure_kpa` to `pressure_pa` (a 1000x unit
change) without updating the feature name. Because the team used RobustScaler (median/IQR),
the model kept working — median and IQR both scaled by 1000 too, so `(x-median)/IQR` was
numerically identical before and after the bug. This masked the bug for 4 months; it was
only caught when a downstream feature (`pressure_per_volume`, a raw ratio, not scaled)
started producing predictions 1000x too large. Lesson: robust scalers make some bugs
invisible precisely because they're doing their job (removing scale sensitivity) — always
also log raw feature statistics (min/max/mean) per batch to catch unit/schema drift that
scaling would otherwise hide.

**3. One-hot encoding a 50,000-category "product_sku" feature caused a 40x training slowdown and OOM on a 16GB machine.**
Root cause: `OneHotEncoder` on 50,000 unique SKUs across 2M rows created a sparse matrix
with 2,000,000 × 50,000 = 100 billion entries (even sparse, the metadata overhead and
downstream dense operations in a gradient boosting library exceeded memory). Diagnosis:
`X.shape` after `ohe.fit_transform` showed 50,000+ columns; `nbytes` on the resulting
array explained the OOM immediately. Fix: switched to target encoding (1 column) plus a
frequency-encoding fallback for SKUs the encoder hadn't seen — cut memory by ~4 orders of
magnitude and training time from ~90 minutes to ~2 minutes.

**4. A missingness indicator became the single most important feature — and revealed a broken upstream ETL job, not a genuine signal.**
`account_age_was_missing` had a feature importance of 0.41 (higher than any real feature)
in a churn model. Root cause: a join in the ETL pipeline silently dropped rows for accounts
created before a schema migration date, so "missing account_age" was actually 100%
correlated with "account created before 2023-01-01" — a covariate-shift artifact, not
a real churn signal. Diagnosis: cross-tabulating the missingness indicator against
account creation timestamps showed a hard cutoff at the exact migration date. Fix: fixed
the ETL join, backfilled the affected 8% of rows, and the missingness indicator's
importance dropped to 0.02 (its true, minor signal).

**5. Log-transforming a feature that already contained negative values silently produced NaNs that were mean-imputed away, hiding the bug for weeks.**
`df['log_profit'] = np.log1p(df['profit'])` was applied to a "profit" column that could be
negative (losses). `log1p(x)` is undefined for x < -1, producing NaN. Because a
downstream `SimpleImputer(strategy='mean')` ran right after, the NaNs were silently
filled with the mean of the (correctly computed) log values, giving every loss-making
row an artificially moderate feature value instead of a strongly negative one. Diagnosis:
model consistently underestimated losses; plotting `log_profit` distribution showed a
suspicious spike exactly at the imputed mean value. Fix: use `np.sign(x) * np.log1p(np.abs(x))`
for features that can be negative, or shift the feature to be non-negative before
log-transforming, and always check `np.isnan(X).sum()` immediately after any transform,
before imputation runs.

---

## Interview-Level Drills

### D1. Derive the smoothed target-encoding formula from a Bayesian perspective and show why it reduces to naive target encoding as n → ∞.

**Answer:** Treat the true category mean as an unknown parameter θ_c with a prior
belief centered at the global mean ȳ, and treat the m "pseudo-observations" as encoding
the strength of that prior (equivalent to a Beta/Normal-conjugate setup for a mean).
The posterior mean under a conjugate update is a precision-weighted average of the prior
mean and the sample mean: `posterior_mean = (n_c·ȳ_c + m·ȳ)/(n_c + m)`, where n_c acts as
the "precision" (amount of evidence) of the sample mean and m is the precision of the
prior. As n_c → ∞, the n_c·ȳ_c term dominates the numerator and n_c dominates the
denominator, so the ratio → ȳ_c — the prior's influence vanishes because it's a constant
amount of evidence (m) being swamped by an unbounded amount of real evidence (n_c). As
n_c → 0, the m·ȳ term dominates both, so the ratio → ȳ. This is structurally identical
to Laplace smoothing in Naive Bayes, where m plays the role of the smoothing pseudocount.

### D2. Why does StandardScaler have a breakdown point of 0%, and what does that mean numerically?

**Answer:** Breakdown point is the smallest fraction of corrupted data that can make an
estimator arbitrarily wrong. StandardScaler's mean is `Σx_i / n` — a single point x_k
replaced by any value M makes the mean shift by `(M - x_k)/n`, which is UNBOUNDED as
M → ∞. So even one corrupted point (1/n of the data, → 0% as n → ∞) can send the mean
to infinity. Std is even more sensitive since it involves squared deviations from an
already-corrupted mean. Median has a 50% breakdown point: you'd need to corrupt more
than half the data before the median itself becomes unbounded, because the median is
defined by ORDER (position), not by SUM — no single value, however extreme, can move the
middle-ranked element past where the true middle values sit, unless more than half the
data is corrupted.

### D3. You one-hot encode a categorical feature with sklearn's `OneHotEncoder(handle_unknown='ignore')` in production. A category appears at inference time that never appeared in training. What happens numerically, and is that the right behavior?

**Answer:** With `handle_unknown='ignore'`, the unseen category produces an all-zero
row for that feature's one-hot block (none of the learned columns fire). This is
equivalent to a category with zero signal in every dimension the model was trained on
— the model treats it identically to whichever category the intercept/bias term
implicitly represents. Whether this is "right" depends on the base rate for unseen
categories: if 0.1% of production traffic is truly novel categories, an all-zero
encoding is an acceptable default. If instead a large fraction of inference-time
categories are unseen (e.g., you're onboarding new product SKUs constantly), this
silently degrades a meaningful chunk of predictions to a generic baseline — the fix is
to retrain more frequently, or fall back to frequency/target encoding for that feature
instead of one-hot.

### D4. What breaks in a feature pipeline at 10x data scale that didn't break at the original scale?

**Answer:** Several mechanisms: (1) `OneHotEncoder` on a categorical column whose
cardinality grows with data volume (e.g., user IDs) — the encoded matrix grows
O(n_rows × n_categories), and n_categories itself grows with n_rows, giving
super-linear memory growth, not linear. (2) `KNNImputer` has O(n²) pairwise-distance
cost in the naive implementation — 10x the rows means up to 100x the compute for
imputation alone. (3) Target encoding computed via a naive groupby-then-merge can hit
memory limits when the number of distinct groups times the number of CV folds grows.
(4) `PolynomialFeatures(degree=2)` on d features produces O(d²) columns regardless of
row count, but at 10x rows, previously-tractable O(d²) column counts can now exceed
available RAM when combined with the larger row count. The fix pattern across all four:
switch to streaming/incremental fits (e.g., `partial_fit`), approximate algorithms
(approximate nearest neighbors for imputation), or algorithms with sub-quadratic scaling.

### D5. A model's cross-validated AUC is 0.97 for a "will this customer default" problem. What's the first feature-engineering-specific thing you check before believing this number?

**Answer:** Check every feature for temporal validity — for each feature, ask "was this
value known at the moment the prediction would actually be made, or does it require
information from after the prediction point (or from the outcome itself)?" Concretely:
sort features by their correlation with the target and manually inspect the top 3–5 for
any name suggesting downstream information (`_status`, `_outcome`, `_flag`,
`resolved_date`, anything computed after loan origination). An AUC of 0.97 on a
default-prediction task (where realistic AUCs are typically 0.70–0.85) is a strong prior
that at least one feature encodes the outcome, directly or through a near-deterministic
proxy — this is the single most common cause of "too good to be true" tabular ML results.

### D6. Derive why adding an interaction feature `x1 × x2` can let a linear model fit data that it otherwise couldn't, using the XOR-style example y = 1 if (x1>0) XOR (x2>0) else 0.

**Answer:** A linear model computes `ŷ = w0 + w1·x1 + w2·x2`, which is a linear function
of the inputs — its decision boundary `w0 + w1·x1 + w2·x2 = 0` is a single straight line,
which provably cannot separate the four XOR quadrants (this is the same argument as
Lesson 12's XOR proof). Now add the interaction term: `ŷ = w0 + w1·x1 + w2·x2 + w3·(x1·x2)`.
The product `x1·x2` is positive when x1 and x2 have the SAME sign and negative when they
have OPPOSITE signs — which is exactly the XOR label structure (same-sign quadrants are
one class, opposite-sign quadrants are the other). Setting w1=w2=0, w3=-1, w0=0 gives
`ŷ = -x1·x2`, which is positive (predict class 1) exactly when x1,x2 have opposite signs
— solving XOR with a linear model in the augmented feature space. This is precisely why
tree-based models, which discover multiplicative-like interactions automatically via
sequential splits, often dominate linear models on tabular data without manual feature
engineering — but manual interaction terms let a linear model recover the same expressive
power for the specific interactions you think to create.

---

## Hands-On Practice Tasks

### Task 1 — Complete Feature Engineering Pipeline on Real Data

```python
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
import seaborn as sns

# Load the bank marketing dataset (predict if customer will subscribe to term deposit)
df = sns.load_dataset('titanic')  # Use titanic as accessible example

# Let's use a richer dataset — simulate bank churn data
np.random.seed(42)
n = 2000
df = pd.DataFrame({
    'age':         np.random.randint(18, 70, n),
    'tenure_months': np.random.randint(0, 120, n),
    'balance':     np.random.exponential(2000, n),
    'num_products': np.random.randint(1, 5, n),
    'credit_score': np.random.randint(300, 850, n),
    'country':     np.random.choice(['France', 'Spain', 'Germany'], n),
    'gender':      np.random.choice(['Male', 'Female'], n),
    'has_card':    np.random.randint(0, 2, n),
    'is_active':   np.random.randint(0, 2, n),
})
# Target: churned (1=yes)
df['churned'] = ((df['age'] > 45) & (df['tenure_months'] < 24) & 
                  (df['balance'] < 1000)).astype(int)
df.loc[np.random.choice(df.index, 100), 'churned'] = 1  # random noise

# Add some missing values
df.loc[np.random.choice(n, 50), 'balance'] = np.nan
df.loc[np.random.choice(n, 30), 'credit_score'] = np.nan

print(f"Dataset shape: {df.shape}")
print(f"Churn rate: {df['churned'].mean():.1%}")
print(f"Missing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")

# FEATURE ENGINEERING
df['balance_per_product'] = df['balance'] / df['num_products']
df['is_senior'] = (df['age'] > 50).astype(int)
df['high_credit'] = (df['credit_score'] > 700).astype(int)
df['long_tenure'] = (df['tenure_months'] > 60).astype(int)
df['age_group'] = pd.cut(df['age'], bins=[0,25,40,55,100], labels=['Young','Mid','Senior','Elder'])

X = df.drop('churned', axis=1)
y = df['churned']

# Define column types
num_features = ['age', 'tenure_months', 'balance', 'num_products', 
                 'credit_score', 'balance_per_product']
cat_features = ['country', 'gender', 'age_group']
bin_features = ['has_card', 'is_active', 'is_senior', 'high_credit', 'long_tenure']

# Build pipeline
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
])
cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse=False)),
])

preprocessor = ColumnTransformer([
    ('num', num_pipeline, num_features),
    ('cat', cat_pipeline, cat_features),
    ('bin', 'passthrough', bin_features),
])

full_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('model', GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=42))
])

# Evaluate
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(full_pipeline, X, y, cv=skf, scoring='roc_auc')
print(f"\nCV ROC-AUC: {scores.mean():.4f} ± {scores.std():.4f}")

# Feature importance after fit
full_pipeline.fit(X, y)
feature_names = (num_features + 
                 full_pipeline['preprocessor'].named_transformers_['cat']['encoder'].get_feature_names_out(cat_features).tolist() +
                 bin_features)
importances = pd.Series(full_pipeline['model'].feature_importances_, index=feature_names)
print("\nTop 10 features:")
print(importances.nlargest(10).round(4))
```

---

### Task 2 — Detect and Fix Data Leakage

```python
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler

# Simulate credit card transaction data
np.random.seed(42)
n = 10000
df = pd.DataFrame({
    'transaction_amount': np.random.exponential(100, n),
    'merchant_category': np.random.choice(['grocery', 'gas', 'restaurant', 'online'], n),
    'time_of_day': np.random.randint(0, 24, n),
    'card_holder_age': np.random.randint(18, 80, n),
    'is_foreign': np.random.choice([0, 1], n, p=[0.9, 0.1]),
})
df['is_fraud'] = ((df['transaction_amount'] > 500) & (df['is_foreign'] == 1)).astype(int)
df.loc[np.random.choice(df.index, 200), 'is_fraud'] = 1

print(f"Fraud rate: {df['is_fraud'].mean():.2%}")

# LEAKY FEATURE: 'fraud_flag' is set AFTER fraud is detected
df['fraud_flag'] = df['is_fraud']  # this would never be available at prediction time!

X = df.drop('is_fraud', axis=1)
y = df['is_fraud']

# Encode categorical
X = pd.get_dummies(X, columns=['merchant_category'])

# Model with leaky feature
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

lr = LogisticRegression(class_weight='balanced', max_iter=500)
lr.fit(X_train_s, y_train)
from sklearn.metrics import roc_auc_score
print(f"\nWith leaky feature 'fraud_flag': AUC = {roc_auc_score(y_test, lr.predict_proba(X_test_s)[:,1]):.4f}")
print("This looks amazing — but it's a lie. fraud_flag is the target, just renamed!")

# Model without leaky feature
X_no_leak = X.drop('fraud_flag', axis=1)
X_train, X_test, y_train, y_test = train_test_split(X_no_leak, y, test_size=0.2)
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

lr.fit(X_train_s, y_train)
print(f"Without leaky feature:          AUC = {roc_auc_score(y_test, lr.predict_proba(X_test_s)[:,1]):.4f}")
print("This is the REAL performance. Always ask: 'Would I have this feature at prediction time?'")
```

---

## What Top 1% Engineers Know

**1. Feature engineering is where models are won or lost.**
An average engineer with great features beats a top engineer with bad features. Before
trying the next algorithm, ask: "Have I created every reasonable feature from the data?"
Domain knowledge → features → model. This is the correct order of effort.

**2. Always check for leakage before claiming victory.**
For each feature, ask: "Would I know this value at the exact moment I need to make the prediction?"
If the answer is "only after the event I'm predicting", it's leakage. Common leakage:
using future data in time series, using the outcome or its proxies as a feature.

**3. Interaction features often unlock the most signal.**
Linear models can't discover "age AND debt_ratio predict default", they need you to create
the interaction `age × debt_ratio`. Tree models discover interactions automatically — which
is one reason they dominate tabular data. But even for trees, well-crafted domain-specific
interactions (price_per_sqft, revenue_per_employee) consistently improve performance.
