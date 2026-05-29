# Lesson 29 — Data Pipelines: Pandas, Polars, and Feature Stores

## Goal
Build production data pipelines that feed ML models reliably.
Data engineering is the unglamorous work that makes production ML possible.

## Prerequisites
Lesson 11 — Feature Engineering

## After This Lesson You Will Be Able To
- Build efficient data pipelines with Pandas and Polars
- Handle production data issues (missing values, schema drift, outliers)
- Implement feature stores for training/serving consistency
- Build reproducible preprocessing pipelines

---

## The Data Pipeline Problem

```
DEVELOPMENT:
  Load CSV → clean → transform → train model → 93% accuracy

PRODUCTION (6 months later):
  Real-time data → different format → missing columns → scaled differently
  Model accuracy: 61%

The gap between dev data and prod data is the #1 cause of production ML failures.
A data pipeline makes preprocessing reproducible, testable, and monitored.
```

---

## Pandas — The Standard for Tabular Data

```python
import pandas as pd
import numpy as np

# Loading data efficiently
df = pd.read_csv('data.csv',
    dtype={'age': 'Int32', 'salary': 'float32'},  # explicit types = less memory
    parse_dates=['signup_date'],                   # auto-parse datetime
    na_values=['N/A', 'null', '-', ''],            # define what counts as NaN
)

# Data profiling (always do this first)
print(df.shape)                    # (rows, cols)
print(df.dtypes)                   # column types
print(df.isnull().sum())           # missing values per column
print(df.describe())               # statistics
print(df.duplicated().sum())       # duplicate rows

# Data cleaning chain
df = (df
    .drop_duplicates()
    .dropna(subset=['target'])            # drop rows with missing target
    .rename(columns={'old_name': 'new'})  # rename columns
    .assign(
        age=df['age'].clip(0, 120),       # clip outliers
        salary=df['salary'].fillna(df['salary'].median()),
        signup_year=df['signup_date'].dt.year,
        is_premium=(df['plan'] == 'premium').astype(int)
    )
    .query('salary > 0')                  # filter invalid values
)
```

### Efficient Operations

```python
# SLOW: apply() for row-by-row operations
df['category'] = df['text'].apply(lambda x: classify(x))  # Python loop

# FAST: vectorized operations
df['text_length'] = df['text'].str.len()                    # vectorized
df['log_salary']  = np.log1p(df['salary'])                  # vectorized
df['senior']      = (df['age'] > 50).astype(int)            # vectorized

# Use apply() only when no vectorized alternative exists
# For complex row logic: consider Polars or batch processing

# GroupBy transformations
df['salary_rank_in_dept'] = df.groupby('department')['salary'].rank(pct=True)
df['dept_avg_salary']     = df.groupby('department')['salary'].transform('mean')

# Merge datasets
result = pd.merge(df, lookup_table, on='customer_id', how='left')
```

---

## Polars — The Modern Fast Alternative

Polars is 5-50× faster than Pandas for large datasets (parallelized, lazy evaluation).

```python
import polars as pl

# Lazy evaluation: builds a query plan, executes only when needed
df = (
    pl.scan_csv('large_data.csv')       # lazy — doesn't load yet
    .filter(pl.col('salary') > 0)
    .with_columns([
        pl.col('age').clip(0, 120),
        pl.col('salary').fill_null(pl.col('salary').median()),
        (pl.col('age') > 50).cast(pl.Int8).alias('senior'),
        pl.col('signup_date').str.to_datetime().dt.year().alias('signup_year'),
    ])
    .groupby('department')
    .agg([
        pl.col('salary').mean().alias('avg_salary'),
        pl.col('salary').std().alias('std_salary'),
        pl.count().alias('n_employees'),
    ])
    .collect()                           # execute now
)

# Polars vs Pandas for 10M rows:
# pd.read_csv:     ~12s
# pl.read_csv:      ~1s
# GroupBy + agg:
#   Pandas:  ~4s
#   Polars:  ~0.3s
```

---

## Building a Reproducible Pipeline

The key: fit all preprocessing parameters on training data ONLY.
Save those parameters. Apply same parameters to new data.

```python
import pickle
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

class ProductionPipeline:
    def __init__(self):
        self.scalers  = {}
        self.imputers = {}
        self.feature_stats = {}
        self.fitted = False

    def fit(self, df: pd.DataFrame) -> 'ProductionPipeline':
        """Learn preprocessing parameters from TRAINING DATA ONLY."""
        self._fit_imputers(df)
        self._fit_scalers(df)
        self._compute_stats(df)
        self.fitted = True
        return self

    def _fit_imputers(self, df):
        num_cols = df.select_dtypes(include='number').columns
        for col in num_cols:
            imp = SimpleImputer(strategy='median')
            imp.fit(df[[col]])
            self.imputers[col] = imp

    def _fit_scalers(self, df):
        num_cols = df.select_dtypes(include='number').columns
        for col in num_cols:
            scaler = StandardScaler()
            imputed = self.imputers[col].transform(df[[col]])
            scaler.fit(imputed)
            self.scalers[col] = scaler

    def _compute_stats(self, df):
        """Store stats for anomaly detection at serving time."""
        num_cols = df.select_dtypes(include='number').columns
        for col in num_cols:
            self.feature_stats[col] = {
                'min': df[col].min(),
                'max': df[col].max(),
                'q1':  df[col].quantile(0.25),
                'q99': df[col].quantile(0.99),
            }

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted transformations to new data."""
        assert self.fitted, "Must call fit() first"
        df = df.copy()

        # Check for new/missing columns
        fitted_cols  = set(self.scalers.keys())
        incoming_cols = set(df.select_dtypes(include='number').columns)
        missing = fitted_cols - incoming_cols
        if missing:
            raise ValueError(f"Missing columns at inference: {missing}")

        # Apply same transformations
        for col in self.scalers:
            if col in df.columns:
                df[col] = self.imputers[col].transform(df[[col]])
                df[col] = self.scalers[col].transform(df[[col]])

        return df

    def fit_transform(self, df):
        return self.fit(df).transform(df)

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path):
        with open(path, 'rb') as f:
            return pickle.load(f)


# TRAINING:
pipeline = ProductionPipeline()
X_train_processed = pipeline.fit_transform(X_train)
pipeline.save('preprocessing_pipeline.pkl')   # save fitted pipeline

# PRODUCTION INFERENCE:
pipeline = ProductionPipeline.load('preprocessing_pipeline.pkl')   # load
X_new_processed = pipeline.transform(X_new)   # same parameters as training
```

---

## Data Validation — Catching Problems Before They Break Models

```python
import pandera as pa
from pandera import Column, DataFrameSchema, Check

# Define schema for incoming data
schema = DataFrameSchema({
    "age": Column(float, [
        Check(lambda x: x.between(0, 120), error="Age out of range"),
        Check(lambda x: x.notna(), error="Age cannot be null"),
    ]),
    "salary": Column(float, [
        Check(lambda x: x > 0, error="Salary must be positive"),
    ]),
    "email": Column(str, [
        Check(lambda x: x.str.contains('@'), error="Invalid email format"),
    ]),
    "category": Column(str, [
        Check(lambda x: x.isin(['A', 'B', 'C']), error="Invalid category"),
    ]),
})

def process_incoming_data(df):
    try:
        schema.validate(df, lazy=True)  # collect ALL errors, not just first
    except pa.errors.SchemaErrors as e:
        print("Validation failures:")
        print(e.failure_cases)
        # Log, alert, or reject batch based on severity
        raise

    return pipeline.transform(df)
```

---

## Feature Stores — Solving Training/Serving Skew

**Training/serving skew:** features computed differently during training vs production.

```
Training:
  avg_purchases = customer_purchases_last_30d.mean()
  Computed from CSV snapshot of historical data

Production:
  avg_purchases = current_session_purchases.mean()
  Computed from real-time data → DIFFERENT LOGIC → different values

Feature store: one place to define and compute features.
Same code runs at training time and serving time.
```

```python
# Simplified feature store using Redis for serving + Pandas for training
import redis
import json

class SimpleFeatureStore:
    def __init__(self, redis_client=None):
        self.redis = redis_client or redis.Redis(host='localhost', port=6379)
        self.feature_computations = {}

    def register_feature(self, name, computation_fn):
        """Register a feature computation function."""
        self.feature_computations[name] = computation_fn

    def materialize(self, entity_df):
        """Compute and store features for all entities."""
        for feature_name, fn in self.feature_computations.items():
            values = fn(entity_df)
            for entity_id, value in zip(entity_df['entity_id'], values):
                self.redis.hset(f"features:{entity_id}", feature_name, value)

    def get_features(self, entity_id, feature_names):
        """Retrieve features for a single entity (serving time)."""
        features = self.redis.hgetall(f"features:{entity_id}")
        return {
            name: float(features.get(name.encode(), 0))
            for name in feature_names
        }

# Define features once
store = SimpleFeatureStore()

store.register_feature(
    'avg_purchase_30d',
    lambda df: df.groupby('customer_id')['amount'].transform('mean')
)
store.register_feature(
    'days_since_last_login',
    lambda df: (pd.Timestamp.now() - df['last_login']).dt.days
)

# Training: compute from historical data
store.materialize(historical_df)
train_features = [store.get_features(id, ['avg_purchase_30d', 'days_since_last_login'])
                  for id in customer_ids]

# Serving: same feature computation, same values
serving_features = store.get_features(customer_id, ['avg_purchase_30d', 'days_since_last_login'])
```

---

## Summary

- Pandas: standard for medium data (fits in memory). Master vectorized operations.
- Polars: 5-50× faster for large data. Use lazy evaluation for efficiency.
- Reproducible pipeline: fit on training data, save parameters, apply same params at inference
- Data validation: check schema, ranges, and allowed values before feeding the model
- Feature store: single definition of features used at both training and serving time

---

## Check Your Understanding — Q&A

### Q1. Your model worked great last month but accuracy dropped this month. No code changed. What do you investigate?

**Answer:** Data drift. (1) Distribution shift: check if input feature distributions changed
using statistical tests (KS test, PSI). (2) Schema drift: new categories in categorical
features, new/missing columns. (3) Label drift: ground truth distribution changed (class
balance shifted). (4) Pipeline bug: a data source changed format and your pipeline handles
it incorrectly. Monitor feature distributions continuously in production and alert when
they deviate significantly from training distribution.

---

### Q2. Why does fitting the scaler on all data (train + test) before splitting cause data leakage?

**Answer:** StandardScaler computes mean and std from the data you pass. If you include test
data, the scaler learns information about test data (its mean, its outliers). The scaled test
values then reflect test data characteristics that the model should never have seen during
training. In production, you won't have future data to compute statistics from — you'll only
have the training statistics. This gap causes worse-than-expected production performance.
Always: split first, fit scaler on train only, transform both with train statistics.

---

### Q3. Your Pandas code takes 45 minutes to process 5M rows. What would you try first?

**Answer:** (1) Profile to find the bottleneck: `%timeit` on each step. (2) Replace `.apply()`
with vectorized operations — most of the speedup comes here. (3) Use Polars (same code, 10-50×
faster). (4) Use appropriate dtypes — `int64` to `int32`, `float64` to `float32` halves
memory and speeds computation. (5) Use `chunksize` in `read_csv` for out-of-core processing.
(6) Parallelize with `pandarallel` or `dask`. Most common fix: a single `.apply()` that
should be vectorized.

---

### Q4. What is training-serving skew and why is it dangerous?

**Answer:** Training-serving skew is when features are computed differently during model
training vs production serving. Example: training averages the last 30 days of purchase history
from a static dataset; serving averages 30 days from a real-time database that includes
returns and cancellations that the training data didn't. The model learned from one distribution
but gets inputs from a different distribution. Accuracy in development is excellent but
production accuracy is much worse — and crucially, you won't notice until you measure production
outcomes. Feature stores fix this by ensuring one definition runs in both contexts.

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
