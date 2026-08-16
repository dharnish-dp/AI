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

## Pipeline Throughput, Little's Law, and Backpressure

Every pipeline is a chain of stages, each with a maximum processing rate (capacity) μ.
Data arrives at a rate λ. Understanding what happens when λ and μ diverge — per stage —
is the difference between a pipeline that degrades gracefully and one that OOM-crashes
at 2am.

```
STAGE MODEL:

  λ (arrival rate) ──▶ [ QUEUE ] ──▶ [ WORKER, capacity μ ] ──▶ downstream
                          Q(t)

  If λ ≤ μ:  queue stays small, system is "stable"
  If λ > μ:  queue grows without bound, system is "unstable"
```

### Deriving Little's Law (L = λW) from first principles

Little's Law relates three quantities for ANY stable queueing system, regardless of
arrival distribution or service discipline:
- **L** = average number of items in the system (queued + being processed)
- **λ** = average arrival rate (items/sec)
- **W** = average time an item spends in the system (seconds)

**Derivation.** Observe the system over a long time window of length `T` seconds.
Let `N(t)` = number of items in the system at time `t`.

1. Total number of arrivals during `T` is, by definition of the arrival rate:
   `A = λ·T`
2. Each item `i` spends `w_i` seconds in the system. The total person-seconds
   (item-seconds) accumulated by all items that passed through is:
   `Σ w_i` (summed over all `A` items)
3. By definition, the average time in system is:
   `W = (Σ w_i) / A  ⟹  Σ w_i = A·W = λ·T·W`
4. Now compute the SAME total item-seconds a different way: `∫₀ᵀ N(t) dt` is the
   area under the "number in system" curve — it counts, for every instant, how
   many items are present, integrated over time. This is mathematically the same
   quantity as `Σ w_i` (each item contributes exactly `w_i` seconds to the area,
   during the interval it was present).
   `∫₀ᵀ N(t) dt = Σ w_i`
5. The average number in system over the window is, by definition:
   `L = (1/T) ∫₀ᵀ N(t) dt  ⟹  ∫₀ᵀ N(t) dt = L·T`
6. Set the two expressions for the same quantity equal:
   `L·T = λ·T·W`
7. Divide both sides by `T` (T > 0, cancels cleanly):
   `L = λ·W`

That's Little's Law. No assumption was made about arrival pattern (Poisson, bursty,
deterministic) or service time distribution — it holds for any stable system in
steady state. That generality is exactly why it's useful for sizing real pipeline
buffers without needing to know the full statistical shape of your traffic.

**Applying it to a real stage.** A Kafka consumer stage ingests events at
λ = 2,000 events/sec. Instrumentation shows the average end-to-end time an event
spends between arriving in the topic and being fully processed is W = 150 ms = 0.15 s.

```
L = λW = 2,000 events/sec × 0.15 s = 300 events

Interpretation: at steady state, this stage typically holds ~300 events
"in flight" (queued + being processed) at any instant.
```

Consequence for capacity planning: if you provision an in-memory buffer/queue for
this stage with capacity < 300, you will drop or block under perfectly normal,
non-degraded operation — this isn't even a failure case, it's the expected steady
state. A safe buffer size adds margin for variance in W and λ, e.g. 3× the Little's
Law estimate: `buffer_size = 3 × 300 = 900` slots.

### Deriving backpressure propagation

Now consider what happens when a downstream stage's capacity μ drops below the
upstream arrival rate λ (a slow database write, a GC pause, a scaled-down pod).

Model the queue length `Q(t)` in front of the slow stage. Items arrive at rate λ
and are drained at rate μ. The net rate of change of queue length is:

```
dQ/dt = λ - μ
```

If λ > μ (arrivals outpace processing), this is a positive constant, so `Q(t)`
grows **linearly**:

```
Q(t) = Q(0) + (λ - μ)·t
```

Given a finite buffer of capacity `B`, solve for the time until the buffer fills:

```
B = Q(0) + (λ - μ)·t_fill
t_fill = (B - Q(0)) / (λ - μ)
```

Once the buffer hits `B`, the stage MUST do one of two things: drop new items, or
signal the producer to stop/slow down — this signal, propagating from a saturated
consumer back to its producer, is backpressure. If every stage in the chain
correctly propagates this signal upstream, the entire pipeline's effective
throughput becomes capped by its slowest stage:

```
Pipeline max throughput = min(μ₁, μ₂, ..., μₙ)   ← the bottleneck law
```

This is why a pipeline with 5 fast stages and 1 slow stage runs at the speed of the
slow stage — every upstream stage that respects backpressure is throttled down to
match it. The danger case (see Failure Modes below) is when backpressure is
*not* correctly propagated — for example, an unbounded in-memory queue that never
signals the producer to slow down. Then `Q(t)` grows forever instead of being capped
at `B`, and the failure mode shifts from "dropped/delayed messages" to
"out-of-memory crash."

### Worked Example 1 — bottleneck identification and buffer sizing in a 4-stage pipeline

```
[ Ingest ] ──▶ [ Parse/Validate ] ──▶ [ Feature Compute ] ──▶ [ Write to Feature Store ]
  μ1=5,000/s      μ2=3,200/s              μ3=1,800/s               μ4=2,500/s
```

**Step 1 — find the bottleneck.** By the bottleneck law:
`max throughput = min(5000, 3200, 1800, 2500) = 1,800 events/sec` — the Feature
Compute stage. No amount of tuning the other three stages raises overall pipeline
throughput past 1,800/s; only speeding up Feature Compute (or adding parallel
workers to it) helps.

**Step 2 — quantify the queue buildup ahead of the bottleneck.** Suppose the
upstream Parse/Validate stage is running at its own steady rate of 3,200 events/sec
(itself not currently bottlenecked), feeding the Feature Compute stage. Since
3,200 > 1,800, the queue in front of Feature Compute grows at:

```
dQ/dt = λ - μ = 3,200 - 1,800 = 1,400 events/sec
```

If it takes 10 seconds for the downstream backpressure signal to reach and throttle
the Parse/Validate stage (typical for buffered systems with polling-based flow
control), the queue accumulates:

```
Q(10s) = 1,400 events/sec × 10 s = 14,000 events
```

So the in-memory buffer feeding Feature Compute needs capacity ≥ 14,000 items just
to survive the backpressure reaction time, or it will drop data or crash before the
signal even takes effect.

**Step 3 — size the steady-state buffer with Little's Law.** Once the pipeline
settles at its bottleneck-capped rate (λ_effective = 1,800/s, matching μ3), suppose
monitoring shows the Feature Compute stage's average time-in-system (queueing +
processing, under this near-100%-utilization load) is W = 40 ms = 0.04 s. Then:

```
L = λW = 1,800 × 0.04 = 72 events

typically resident in the Feature Compute stage's internal queue+worker at once.
```

A production-safe buffer allocates margin above this steady-state number — e.g. 3×
for variance — so `72 × 3 = 216` slots for steady-state operation, PLUS the
14,000-item transient buffer computed in Step 2 to survive the reaction-time spike.
These are two different numbers answering two different questions: 216 is "how much
do I need just to run," 14,000 is "how much do I need to survive a burst before
backpressure kicks in."

---

## Partitioning, Data Skew, and Parallel Speedup Limits

Splitting data across N partitions (Spark, Kafka, distributed feature computation)
gives you at best an N× speedup — and that "at best" is doing a lot of work. It
only holds when data is distributed evenly. When it isn't, the wall-clock time of
the whole job is dictated by the SLOWEST partition, not the average one — because a
parallel job can't finish until every worker finishes.

```
IDEAL (uniform):                    SKEWED (one hot partition):

 P1 ██████ 20s                       P1 ██████ 20s
 P2 ██████ 20s                       P2 ██████ 20s
 P3 ██████ 20s      all finish       P3 ██████ 20s     9 workers idle,
 ...                together         ...                waiting on P10
 P10 ██████ 20s     at t=20s         P10 ████████████████████████████ 200s

 Wall time = 20s                     Wall time = 200s (governed by P10)
```

### Worked Example 2 (harder) — quantifying the slowdown from a 10× hot partition

Setup: 100M total rows split across 10 partitions, each processed by one worker at
a fixed rate of 50,000 rows/sec.

**Baseline (uniform distribution):** each partition gets 100M / 10 = 10M rows.

```
time per partition = 10,000,000 rows / 50,000 rows/sec = 200 s
all 10 run in parallel ⟹ wall time = 200 s
```

**Skewed distribution:** one partition (a single hot key — e.g. one enterprise
customer's `customer_id`) holds 10× the data of each of the other 9. Let `x` =
rows in each of the 9 normal partitions, and the hot partition = `10x`. Total rows
is fixed at 100M:

```
9x + 10x = 100,000,000
19x       = 100,000,000
x         = 5,263,158 rows      (each of the 9 normal partitions)
10x       = 52,631,579 rows     (the hot partition)
```

Processing time for a normal partition:

```
5,263,158 / 50,000 = 105.3 s
```

Processing time for the hot partition:

```
52,631,579 / 50,000 = 1,052.6 s
```

**Wall-clock time for the whole job** = max over all partitions (the job isn't done
until every partition is done) = **1,052.6 s**, even though 9 of 10 workers sit idle
after ~105s.

**Quantify the damage.** Compare to the uniform baseline of 200s for the SAME total
data and SAME worker count:

```
slowdown factor = 1,052.6 / 200 = 5.26×

parallel efficiency = ideal_time / actual_time = 200 / 1,052.6 = 19.0%
```

A single 10×-hot key destroyed 81% of your expected parallel speedup, using
identical hardware and identical total data volume. This is the mechanism behind
"I added more partitions and nothing got faster" — see Failure Mode #5 below. Note
also that simply increasing partition count from 10 to, say, 100 does NOT fix this
if the underlying hash/key still routes all of that customer's events to one
partition (or to a few); the fix has to change how the hot key itself is
distributed (salting/bucketing), not just how many buckets exist.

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

## Failure Modes & Production War Stories

### 1. Schema drift silently zeroing out a feature

An upstream user-profile service renamed a field from `user_id` to `userId` in a
routine refactor, with no contract check on the pipeline's ingestion side. The
pipeline's join key (`user_id`) stopped matching for that source: the join success
rate for that feed dropped from 99.8% to 0% within a 2-hour deploy window. Because
the pipeline used `fillna(0)` defensively during feature assembly, the
`avg_purchase_30d` feature silently defaulted to 0 for roughly 40,000 affected
users instead of erroring. The recommendation model's click-through rate dropped
18% before anyone noticed — because nothing crashed, no alert fired.
**Diagnosis:** a feature-distribution monitor caught the standard deviation of
`avg_purchase_30d` collapsing to 0.0 for a 2-hour window, which is a screaming
outlier compared to its usual std of ~42. **Fix:** enforce a schema contract at the
ingestion boundary (pandera/Great Expectations) that fails loudly — reject the
batch and page an on-call — instead of silently defaulting missing/renamed
columns to 0.

### 2. Unbounded backpressure cascading into an OOM crash

A downstream Postgres write stage slowed down after a migration accidentally
dropped an index used by the write path: its processing capacity μ dropped from
3,000 msgs/sec to 900 msgs/sec. The producer kept emitting at λ = 3,000/sec into an
in-memory queue with **no configured maximum size** (a default that "just worked"
in dev with small data). Using `dQ/dt = λ - μ = 2,100 msgs/sec`, the queue grew
linearly. Each buffered message averaged 2 KB, so memory grew at
`2,100 × 2 KB ≈ 4.1 MB/sec`. Against an 8 GB pod heap limit, the consumer OOM-killed
at roughly `8×10⁹ / 4.1×10⁶ ≈ 1,950 seconds` (~32 minutes) after the slowdown began.
**Diagnosis:** the heap-usage graph showed textbook linear growth (not a leak's
usual sawtooth), and a thread dump right before the crash showed the consumer
thread blocked on the Postgres write call. **Fix:** bound the queue to a fixed
capacity (e.g., 50,000 messages) so it applies real backpressure to the producer
well before OOM, add a circuit breaker on the DB write path, and restore the
missing index.

### 3. Duplicate processing from at-least-once delivery without idempotency

A Kafka consumer wrote aggregated revenue to a database and THEN committed its
offset. It crashed after successfully writing a batch of 500 messages but before
the offset commit persisted. On restart, it re-read and reprocessed the same 500
messages (at-least-once delivery guarantees no message is lost, but says nothing
about duplicates). Because the aggregation used `UPDATE revenue SET total = total
+ batch_amount`, the reprocessed batch was added a second time: $47,300 of
transactions were double-counted in a 5-minute window, overstating that day's
reported revenue by 0.6%. **Diagnosis:** a daily reconciliation job comparing
pipeline output against the source-of-truth payment ledger flagged a mismatch;
binary-searching the time range down to a 5-minute window pinpointed the exact
offset-commit gap. **Fix:** replace increment-based aggregation with an idempotent
upsert keyed on `transaction_id` (`INSERT ... ON CONFLICT (transaction_id) DO
NOTHING`), so replaying the same message twice is a no-op instead of a double
count.

### 4. Clock skew across ingestion hosts corrupting windowed aggregates

A fraud-detection job used event-time processing with 5-minute tumbling windows
and a 30-second allowed-lateness bound (the watermark advances to
`max_observed_event_time - 30s`). Two of the ingestion hosts drifted out of NTP
sync by 90 seconds relative to the rest of the fleet. Events timestamped by the
lagging host arrived with event-times the watermark had already passed by more
than the 30-second tolerance (90s of skew > 30s of allowed lateness), so they were
classified "too late" and dropped rather than aggregated. Over a 3-hour window,
6.2% of that host's events were silently dropped, undercounting the fraud
aggregate for exactly the traffic coming through the skewed host. **Diagnosis:** a
per-host "event lateness" histogram was bimodal — one cluster near 0s (healthy
hosts) and a second cluster near +90s (the skewed host) — which immediately pointed
at clock drift rather than a logic bug. **Fix:** enforce and monitor an NTP/chrony
sync SLA (<5s skew) across all ingestion hosts as a first-class metric, and treat
watermark-based lateness as a signal that must be cross-checked against per-host
clock health, not just tuned by widening the lateness window.

### 5. A silent partition hotspot making one worker 20× slower than the rest

A Kafka topic was partitioned by `hash(customer_id)` into 32 partitions. One
enterprise customer generated 35% of all events, and its `customer_id` hashed to a
single partition. That partition's consumer processed ~1.1M messages/hour versus a
~55K/hour average across the other 31 partitions — a 20× disparity. Consumer-group
lag alerts fired once the hot partition's backlog crossed 4.8M messages, and the
downstream p95 latency SLA (<5s) was breached for hours, reaching p95=340s
specifically for that customer's events (while every other customer's events were
unaffected). **Diagnosis:** a per-partition consumer-lag dashboard showed 1 of 32
lines climbing steadily while the other 31 stayed flat; cross-referencing partition
number against `customer_id` via the hash function confirmed the single hot key.
**Fix:** salt the partition key for high-volume customers (`customer_id +
bucket(0-9)`) to spread that customer's traffic across 10 partitions instead of 1,
and add monitoring that flags per-key traffic share exceeding a threshold (e.g.
>5% of total) before it becomes a hotspot.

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

## Interview-Level Drills

### D1. Derive Little's Law from first principles, then use it to size a queue for a stage processing 2,000 events/sec with 150ms average latency.

**Answer:** Over an observation window `T`, the number of arrivals is `A = λT`. Each
item spends `w_i` seconds in the system, so the total item-seconds accumulated is
`Σw_i`. By definition of average time-in-system, `W = Σw_i / A`, so
`Σw_i = λTW`. That same total item-seconds equals the area under the
"number-in-system" curve, `∫₀ᵀ N(t)dt`, which by definition of average occupancy
equals `L·T`. Setting the two expressions for the identical quantity equal:
`L·T = λTW`, and dividing both sides by `T` gives `L = λW`. This holds for any
arrival pattern and any service discipline in steady state — it's a conservation
law, not a distributional assumption.
Applying it: λ = 2,000/s, W = 0.15s, so `L = 2,000 × 0.15 = 300` events typically
in flight. A production buffer should be sized well above this steady-state
number — e.g. 3× margin for variance — giving a target capacity of `900` slots.
Sizing to exactly 300 means you're at 100% expected utilization with zero slack for
any burst, which will cause drops on the very first above-average traffic spike.

### D2. Why does backpressure without bounded buffers lead to cascading failure? Walk through the mechanism with numbers.

**Answer:** If a downstream stage's processing capacity μ drops below the upstream
arrival rate λ, the queue in front of it grows at `dQ/dt = λ - μ`, which integrates
to linear growth: `Q(t) = Q(0) + (λ-μ)t`. With a BOUNDED buffer of capacity B, this
growth hits a ceiling at `t_fill = (B - Q(0))/(λ-μ)`, at which point the system is
forced to either drop new items or signal the producer to slow down
(backpressure) — a controlled, visible failure mode. With an UNBOUNDED buffer
(e.g., an in-memory list or a queue with no max-size set), there is no ceiling: the
queue keeps growing until it exhausts process memory. Concretely, if λ-μ =
2,100 messages/sec and each message is 2KB, memory grows at `2,100 × 2KB ≈
4.1 MB/sec`; against an 8GB heap limit, that's an OOM kill in about 1,950 seconds
(~32 minutes) — with no warning until the crash, because nothing was watching queue
depth as a first-class metric. The fix is always the same: bound every queue
explicitly, so backpressure becomes a visible, handled signal instead of an
invisible march toward OOM.

### D3. Data volume grows 100× but partition count stays fixed at 16. What breaks, and what's the fix?

**Answer:** Per-partition data volume grows 100× (assuming even distribution
holds), so per-partition processing time grows 100× too, since wall time =
`rows_per_partition / rate_per_worker`. If a job used to run in 200s per partition,
it now takes 20,000s (~5.5 hours) per partition — with only 16 workers still doing
all the work, parallelism didn't grow even though the problem did. Two separate
issues compound this: (1) fixed partition count means fixed parallelism ceiling —
you're not using more machines even though you have 100× more data; (2) if the key
distribution was already somewhat skewed, at 100× the absolute size of that skew
also grows 100×, so the hot partition (using the earlier worked example's numbers,
scaled up) could now be tens of hours instead of ~1,000 seconds. The fix has two
parts: increase partition count roughly proportional to data growth (so per-worker
load stays comparable — e.g. go from 16 to somewhere near 1,600 partitions, subject
to per-partition overhead limits), AND re-examine whether the partition key still
distributes evenly at the new scale — a key that was "fine" at 1× volume (say, one
customer was 3% of traffic) can become a genuine hotspot at 100× volume if that
customer's traffic grew disproportionately. More partitions alone doesn't fix a
skewed key; it just gives the skewed key a bigger single bucket to sit in.

### D4. Pipeline latency suddenly triples. What's the first thing you check?

**Answer:** First, identify WHICH stage regressed, not the pipeline as a whole —
pull per-stage queue-depth / consumer-lag graphs to see which stage's queue is
growing (that's the one whose μ dropped below its λ). Little's Law gives a
precise diagnostic lens here: `L = λW`, so `W = L/λ`. If arrival rate λ is roughly
flat but the number of items in the system L has grown, then the latency increase
is a QUEUEING problem (the stage is falling behind, items are waiting longer before
being touched) rather than a pure service-time regression. If L is flat but
per-item processing time itself grew, that's a SERVICE-TIME problem (the code or a
downstream dependency got slower per item, not more backlogged). Concretely: if
before the incident λ=1,800/s and W=40ms giving L=72, and now W=120ms (3×) while λ
is still ~1,800/s, L has grown to `1,800 × 0.12 = 216` — a real backlog, not just a
per-item slowdown, which points investigation toward "what changed for this
stage's consumer" (recent deploy, a dependency's latency, a hot partition, a
resource limit hit) rather than "did an individual computation get algorithmically
slower." Second-order checks: recent deploys/schema changes, downstream dependency
latency (DB, external API), and whether the regression is uniform across
partitions or concentrated in one (a hotspot, per Failure Mode #5).

### D5. Explain the difference between at-least-once and exactly-once delivery, and why idempotency keys matter.

**Answer:** At-least-once delivery guarantees every message is delivered, but
permits duplicates — a consumer can crash after processing a message but before
committing that it processed it, causing a replay on restart. Exactly-once
delivery guarantees each message has effect exactly once, but is expensive to
implement end-to-end (requires transactional coordination between the message
broker and the sink, e.g. Kafka's transactional producer/consumer API, or
two-phase commit) and many real systems only approximate it. In practice, the
pragmatic and far more common approach is: build on at-least-once delivery (cheap,
well-supported), and make the consumer's WRITE idempotent using a unique key per
event (e.g. `transaction_id`), so replaying the same event twice has the same
effect as processing it once. Concretely: an `UPDATE total = total + amount` is
NOT idempotent — replaying it twice double-counts (as in Failure Mode #3, a
$47,300 overcount from one 5-minute replay window). An `INSERT ... ON CONFLICT
(transaction_id) DO NOTHING` (or an upsert that sets an absolute value rather than
incrementing) IS idempotent — replaying the same transaction_id is a no-op. The
general principle: idempotency turns "how do I guarantee no duplicates ever occur"
(hard, often impossible under network partitions) into "how do I make duplicates
harmless" (comparatively easy, and composes cleanly with at-least-once delivery).

### D6. How would you compute the buffer capacity needed to absorb a traffic burst, given a burst arrival rate and duration?

**Answer:** Use the same queue-growth relation as backpressure analysis:
`dQ/dt = λ_peak - μ`, so over a burst of known duration `T_burst`, the queue grows
by `(λ_peak - μ) × T_burst`, and that's the minimum buffer capacity needed to avoid
dropping data during the burst (assuming the queue is empty going in and drains
back to empty afterward when λ returns to normal, below μ). Worked example: sustained
processing capacity μ = 3,000 msgs/sec, a known traffic spike peaks at λ_peak =
5,000 msgs/sec and lasts T_burst = 30 seconds (e.g. a marketing campaign send or a
retry storm). Required buffer:
`B ≥ (5,000 - 3,000) × 30 = 2,000 × 30 = 60,000 messages`.
Provision the buffer at or somewhat above this number (add margin for burst
duration or peak-rate uncertainty — e.g. 1.5×, giving ~90,000), and separately
verify that the buffer drains back to near-empty during the non-burst periods
between spikes (`λ_normal < μ` must hold on average, or the queue never resets and
each successive burst starts from a nonzero baseline, eventually overflowing even a
well-sized buffer).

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
