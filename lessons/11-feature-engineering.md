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
