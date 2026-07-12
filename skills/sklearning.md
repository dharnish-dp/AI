# Learning scikit-learn (sklearn) — A Guide for Python/NumPy/Pandas Users

You already know Python, NumPy, and pandas. This guide bridges you into `sklearn` using
concepts you already understand, building up to the exact script in `first_project.py`.

---

## 1. The Core ML Workflow (the mental model)

Every supervised ML problem — regardless of library — follows this shape:

```
Data  →  Split into train/test  →  Train a model  →  Predict  →  Evaluate
```

- **Features (`X`)**: your input data, like a pandas DataFrame — rows are samples (e.g. people,
  transactions), columns are measurements (e.g. age, income).
- **Labels (`y`)**: the "answer" for each row — what you're trying to predict.
- **Train set**: the data the model learns from.
- **Test set**: data the model has *never seen*, used to check if it actually learned
  something useful, rather than just memorizing.

**Why split at all?**
If you evaluate on the same data you trained on, a model can score perfectly by memorizing
answers instead of learning the underlying pattern. This is called **overfitting** — good
performance on training data, poor performance on new/unseen data. The test set exists purely
to catch this.

---

## 2. Classification vs. Regression

Two basic problem types in supervised learning:

| Type | Predicts | Example |
|---|---|---|
| **Classification** | A category / class | Spam vs. not spam, disease vs. no disease |
| **Regression** | A continuous number | House price, temperature |

`first_project.py` is a **classification** problem: predicting `0` or `1`.

> Note: `LogisticRegression` has "Regression" in its name but is actually a **classification**
> algorithm — it outputs a probability (0 to 1) and thresholds it into a class. This naming is
> a common early confusion point.

---

## 3. sklearn's Universal API Pattern

This is the single most important thing to learn, because it applies to *every* model in
sklearn — not just Logistic Regression. Once this clicks, learning a new algorithm is just
swapping one line.

```python
model = SomeModel(param1=..., param2=...)  # 1. Create an untrained model
model.fit(X_train, y_train)                # 2. Train it (learn from data)
y_pred = model.predict(X_test)              # 3. Use it to predict on new data
```

Some models also support:
```python
model.predict_proba(X_test)   # probability estimates instead of hard class labels
model.score(X_test, y_test)   # quick accuracy/R² shortcut
```

Whether it's `LogisticRegression`, `RandomForestClassifier`, `SVC`, or `LinearRegression` —
**the pattern never changes**. This consistency is sklearn's biggest strength.

---

## 4. Synthetic Data Generators

Before using real datasets, sklearn lets you generate fake data to practice and prototype:

- `make_classification(...)` — generates fake classification data (features + class labels).
- `make_regression(...)` — generates fake regression data (features + continuous target).

Key parameters in `make_classification`:

| Parameter | Meaning |
|---|---|
| `n_samples` | number of rows (data points) |
| `n_features` | number of columns (measurements per row) |
| `n_informative` | how many of those features actually carry real signal (the rest are noise/redundant) |
| `n_classes` | number of categories to predict (2 = binary) |
| `random_state` | seed so you get the same "random" data every run (reproducibility) |

**Intuition for `n_informative`**: if 10 features exist but only 1 is informative, the model
has very little real signal to learn from → lower accuracy. If 5 of 10 are informative, there's
more signal → higher accuracy. This is exactly what the challenge at the bottom of your script
is testing.

---

## 5. Splitting Data: `train_test_split`

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```

- `test_size=0.2` → 20% of data held out for testing, 80% used for training.
- `random_state=42` → same split every time you run the code (otherwise it's randomly
  shuffled each run, making results hard to compare/debug).
- Returns 4 things, in this fixed order: train features, test features, train labels, test
  labels.

> A single split can be "lucky" or "unlucky" depending on which rows land in train vs. test.
> Later, you'll learn about **cross-validation**, which averages over multiple splits for a
> more reliable estimate. Not needed yet — just know it exists.

---

## 6. Training a Model: `.fit()`

```python
model = LogisticRegression(random_state=42)
model.fit(X_train, y_train)
```

- Creating `LogisticRegression()` just builds an empty, untrained model object.
- `.fit(X, y)` is where actual learning happens: the model looks at each row of `X_train`
  alongside its true label in `y_train`, and adjusts internal numeric parameters (weights) to
  best separate the classes.
- After `.fit()`, the model object is "trained" and holds learned parameters internally
  (e.g. `model.coef_`, `model.intercept_` for linear models).

---

## 7. Predicting: `.predict()`

```python
y_pred = model.predict(X_test)
```

- Feeds the **test features only** (no labels!) into the trained model.
- Returns the model's guessed labels for each test row.
- This is the moment of truth — the model has never seen `X_test` before.

---

## 8. Evaluating Predictions

```python
accuracy_score(y_test, y_pred)
classification_report(y_test, y_pred)
```

- **Accuracy** = fraction of predictions that matched the true label. Simple, intuitive — but
  can be **misleading on imbalanced data** (e.g. if 95% of data is class 0, a model that always
  predicts 0 gets 95% accuracy while learning nothing).
- **`classification_report`** gives a fuller picture, per class:
  - **Precision**: of everything the model *predicted* as class X, how much was actually X?
  - **Recall**: of everything that *is* actually class X, how much did the model catch?
  - **F1-score**: a balance between precision and recall.
  - **Support**: how many true samples of that class existed in the test set.

These matter because different mistakes cost differently in real problems (e.g. missing a
disease diagnosis vs. a false alarm), so "accuracy" alone often isn't enough.

---

## 9. Suggested Learning Order (given your background)

Since you know Python/NumPy/pandas, you can skip most "intro to programming" material. Focus on:

1. ✅ **Concepts above** (this doc) — the vocabulary and mental model.
2. **Try the challenge** in `first_project.py`: change `n_informative` from 5 to 1, re-run, and
   watch accuracy drop. This cements *why* informative features matter.
3. **Swap the model**: try `RandomForestClassifier` or `KNeighborsClassifier` in place of
   `LogisticRegression` — same `.fit()`/`.predict()` pattern, different algorithm. This proves
   the API pattern generalizes.
4. **Try regression**: use `make_regression` + `LinearRegression`, and evaluate with `mean_squared_error`/`r2_score` instead of accuracy. This cements the classification vs. regression distinction hands-on.
5. **Real dataset**: swap `make_classification` for a real pandas DataFrame (e.g. `load_iris()`,
   or a CSV you load yourself) — same workflow, real data.
6. **Later topics** (not needed yet, but good to know exist): feature scaling
   (`StandardScaler`), pipelines (`Pipeline`), cross-validation (`cross_val_score`),
   hyperparameter tuning (`GridSearchCV`).

---

## 10. sklearn Module Map — What Lives Where

`sklearn` is organized into submodules by *purpose*. Knowing this layout means you can guess
where a new tool lives instead of searching every time.

| Submodule | Purpose | Examples |
|---|---|---|
| `sklearn.datasets` | Load or generate datasets | `make_classification`, `make_regression`, `load_iris`, `load_digits` |
| `sklearn.model_selection` | Splitting data, tuning, cross-validation | `train_test_split`, `cross_val_score`, `GridSearchCV`, `KFold` |
| `sklearn.preprocessing` | Transform/scale raw features before training | `StandardScaler`, `MinMaxScaler`, `OneHotEncoder`, `LabelEncoder` |
| `sklearn.linear_model` | Linear algorithms | `LogisticRegression`, `LinearRegression`, `Ridge`, `Lasso` |
| `sklearn.tree` | Decision trees | `DecisionTreeClassifier`, `DecisionTreeRegressor` |
| `sklearn.ensemble` | Combines many models for better accuracy | `RandomForestClassifier`, `GradientBoostingClassifier` |
| `sklearn.neighbors` | Distance-based models | `KNeighborsClassifier`, `KNeighborsRegressor` |
| `sklearn.svm` | Support Vector Machines | `SVC` (classification), `SVR` (regression) |
| `sklearn.cluster` | Unsupervised grouping (no `y` needed) | `KMeans`, `DBSCAN` |
| `sklearn.decomposition` | Dimensionality reduction | `PCA` |
| `sklearn.metrics` | Scoring/evaluating predictions | `accuracy_score`, `classification_report`, `mean_squared_error`, `r2_score`, `confusion_matrix` |
| `sklearn.pipeline` | Chain preprocessing + model into one object | `Pipeline`, `make_pipeline` |

**How to read an import line**, e.g. `from sklearn.linear_model import LogisticRegression`:
`sklearn` (library) → `.linear_model` (submodule, groups linear algorithms) →
`LogisticRegression` (the actual class you're importing). This pattern repeats everywhere —
once you know the submodule names above, you can predict most import lines before seeing them.

---

## 11. The "Estimator" Object — Methods & Attributes You'll See Everywhere

Every model in sklearn (`LogisticRegression`, `RandomForestClassifier`, `KMeans`, etc.) is
called an **estimator**, and they all share a common object shape. Learn this once, reuse it
for every algorithm.

### Methods (things you *call*, with `()`)

| Method | Available on | What it does |
|---|---|---|
| `.fit(X, y)` | all supervised models | Trains the model on features `X` and labels `y`. Returns the model itself, so `model.fit(X, y)` mutates `model` in place. |
| `.fit(X)` | unsupervised models (e.g. `KMeans`) | Same idea, but no labels — finds structure/patterns in `X` alone. |
| `.predict(X)` | all supervised models | Returns predicted labels (classification) or values (regression) for new data `X`. |
| `.predict_proba(X)` | classifiers only (e.g. `LogisticRegression`, `RandomForestClassifier`) | Returns probability of each class per row, instead of a hard label. Shape: `(n_samples, n_classes)`. |
| `.decision_function(X)` | some classifiers (e.g. `SVC`, `LogisticRegression`) | Returns raw confidence scores before thresholding into a class. |
| `.transform(X)` | preprocessors (`StandardScaler`, `PCA`, etc.) | Applies a learned transformation (e.g. scaling) to `X`. |
| `.fit_transform(X)` | preprocessors | Shortcut: `.fit(X)` then `.transform(X)` in one call — common when transforming training data. |
| `.score(X, y)` | most models | Quick single-number performance check: accuracy for classifiers, R² for regressors. |
| `.get_params()` | all estimators | Returns a dict of the model's current hyperparameters — useful for inspection/debugging. |
| `.set_params(**params)` | all estimators | Updates hyperparameters after creation, without rebuilding the object. |

### Attributes (things you *read*, no `()`, only available **after** `.fit()`)

These follow a naming convention: **anything ending in a trailing underscore `_` means it was
learned from data during `.fit()`** — this is a sklearn-wide convention worth memorizing.

| Attribute | Available on | Meaning |
|---|---|---|
| `.coef_` | linear models (`LogisticRegression`, `LinearRegression`) | The learned weight for each feature — how much each feature influences the prediction. |
| `.intercept_` | linear models | The learned bias/offset term. |
| `.classes_` | classifiers | The list of class labels the model learned to predict (e.g. `[0, 1]`). |
| `.feature_importances_` | tree-based models (`RandomForestClassifier`, `DecisionTreeClassifier`) | How much each feature contributed to predictions — higher = more important. |
| `.n_features_in_` | most models | Number of features the model was trained on (useful for sanity-checking new data shapes). |
| `.cluster_centers_` | `KMeans` | The learned coordinates of each cluster's center. |

### Example: inspecting a trained model

```python
model = LogisticRegression(random_state=42)
model.fit(X_train, y_train)

print(model.coef_)        # weight per feature — shape (1, n_features) for binary classification
print(model.intercept_)   # bias term
print(model.classes_)     # [0, 1]

probs = model.predict_proba(X_test)   # e.g. [[0.83, 0.17], [0.05, 0.95], ...]
```

`predict_proba` is worth calling out specifically: `.predict()` just applies a 0.5 cutoff to
these probabilities. If you ever need to tune *how confident* the model must be before
committing to a class (e.g. for a medical diagnosis where false negatives are costly), you work
with `predict_proba` directly instead of `predict`.

### Why `.fit()` returns `self`

You'll often see this shorthand in real code:
```python
model = LogisticRegression().fit(X_train, y_train)
```
This works because `.fit()` returns the model instance itself — letting you chain construction
and training in one line. Functionally identical to writing it on two lines.

---

## 12. Quick Reference: Vocabulary Cheat Sheet

| Term | Meaning |
|---|---|
| Feature | An input column/variable (X) |
| Label / Target | The output you're predicting (y) |
| Sample | One row of data |
| Train set | Data used to teach the model |
| Test set | Unseen data used to evaluate the model |
| Fit / Train | The model learning from data |
| Predict / Inference | The model producing guesses on new data |
| Overfitting | Model memorizes training data, fails on new data |
| Accuracy | % of predictions that were correct |
| Precision | Of predicted positives, how many were actually positive |
| Recall | Of actual positives, how many did the model find |
| random_state | Seed for reproducible randomness |

---

## 13. Preprocessing — Preparing Data Before Training

Real data is messy: different scales, categorical text, missing values. Most models either
perform badly or crash without preprocessing first. `sklearn.preprocessing` handles this.

### Scaling numeric features

Models like `LogisticRegression`, `SVC`, and `KNeighborsClassifier` are sensitive to feature
scale — a feature ranging 0–1,000,000 can dominate one ranging 0–1 even if it's less
important. Tree-based models (`RandomForestClassifier`, `DecisionTreeClassifier`) don't care
about scale, so this step is skippable for those.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # learn mean/std from TRAIN data, then apply
X_test_scaled = scaler.transform(X_test)         # apply the SAME learned mean/std to test data
```

**Critical rule**: always `.fit()` (or `.fit_transform()`) the scaler on `X_train` only, then
`.transform()` (not `.fit_transform()`) on `X_test`. If you fit on the full dataset before
splitting, information about the test set leaks into training — this is called **data
leakage** and makes your evaluation misleadingly optimistic.

- `StandardScaler` — rescales each feature to mean 0, std 1. Most common default choice.
- `MinMaxScaler` — rescales each feature to a fixed range, usually 0–1.

### Encoding categorical data

Models need numbers, not text like `"red"`/`"blue"`/`"green"`.

```python
from sklearn.preprocessing import OneHotEncoder

encoder = OneHotEncoder(sparse_output=False)
colors = [["red"], ["blue"], ["green"], ["blue"]]
encoded = encoder.fit_transform(colors)
# Each category becomes its own 0/1 column — no false ordering implied between categories
```

Use `OneHotEncoder` for input features with no natural order (colors, categories, cities).
Use `LabelEncoder` only for encoding the **target `y`** in classification (e.g. turning
`"cat"`/`"dog"` into `0`/`1`) — not for input features, since it implies an ordering that
usually doesn't exist.

---

## 14. Pipelines — Chaining Steps Into One Object

Manually calling scaler then model works, but it's easy to forget a step or leak data by
mistake. `Pipeline` bundles preprocessing + model into a single object that behaves like any
other estimator — one `.fit()`, one `.predict()`.

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

pipe = make_pipeline(StandardScaler(), LogisticRegression(random_state=42))

pipe.fit(X_train, y_train)          # scales, then trains — in one call
y_pred = pipe.predict(X_test)       # scales test data the same way, then predicts
```

Why this matters in practice: it guarantees the exact same transformation is applied to train
and test data, and it makes cross-validation (next section) and hyperparameter tuning far
simpler, since the whole pipeline can be treated as one model.

---

## 15. Cross-Validation — More Reliable Evaluation

A single `train_test_split` gives one accuracy number, which depends on *which* rows
happened to land in the test set — get a lucky split, and accuracy looks better than the model
really is. **Cross-validation** fixes this by splitting the data multiple ways and averaging.

```python
from sklearn.model_selection import cross_val_score

scores = cross_val_score(model, X, y, cv=5)   # 5-fold cross-validation
print(scores)              # array of 5 accuracy scores, one per fold
print(scores.mean())       # average accuracy — a more trustworthy estimate
print(scores.std())        # how much accuracy varies across folds — a stability signal
```

**How `cv=5` works**: the data is split into 5 equal chunks ("folds"). The model trains on 4
folds and tests on the 1 remaining fold — this repeats 5 times, each fold getting a turn as the
test set. You get 5 scores instead of 1, which also tells you how *stable* the model's
performance is (a small `std` is reassuring; a large one suggests the single-split accuracy you
saw earlier could easily have been misleading).

---

## 16. Hyperparameter Tuning — Finding the Best Settings

Every model has **hyperparameters** — settings you choose before training (e.g.
`n_estimators` for a random forest, `C` for `LogisticRegression`) as opposed to what the model
*learns* during `.fit()`. `GridSearchCV` automates trying many combinations and picking the best.

```python
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier

param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [3, 5, 10, None],
}

grid = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=5)
grid.fit(X_train, y_train)

print(grid.best_params_)   # e.g. {'n_estimators': 100, 'max_depth': 10}
print(grid.best_score_)    # best cross-validated accuracy found
best_model = grid.best_estimator_   # the actual trained model with the winning params
y_pred = best_model.predict(X_test)
```

Under the hood, this trains `3 × 4 = 12` combinations, each evaluated with 5-fold
cross-validation (60 model fits total) — it's slow but thorough. `best_estimator_` is already
trained and ready to use directly with `.predict()`.

---

## 17. Full Worked Example: Classification End-to-End

Putting §13–16 together into one realistic, complete script:

```python
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Data
X, y = make_classification(n_samples=1000, n_features=10, n_informative=5, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Model as a pipeline (scaling + model bundled together)
pipe = make_pipeline(StandardScaler(), RandomForestClassifier(random_state=42))

# 3. Cross-validate on training data to sanity-check before final training
cv_scores = cross_val_score(pipe, X_train, y_train, cv=5)
print(f"CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# 4. Fit on full training set
pipe.fit(X_train, y_train)

# 5. Evaluate on held-out test set
y_pred = pipe.predict(X_test)
print(f"Test accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
```

`confusion_matrix` is worth knowing: it's a table showing exactly which classes get confused
for which — rows are true classes, columns are predicted classes, so the diagonal is correct
predictions and everything off-diagonal is a specific type of mistake.

---

## 18. Regression Example — Predicting a Number Instead of a Category

Same workflow, different problem type and metrics.

```python
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

X, y = make_regression(n_samples=1000, n_features=10, noise=10, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print(f"MSE: {mean_squared_error(y_test, y_pred):.4f}")   # lower is better; penalizes big errors more
print(f"R²:  {r2_score(y_test, y_pred):.4f}")              # 1.0 = perfect, 0.0 = no better than guessing the mean
```

- **MSE (Mean Squared Error)**: average of squared differences between predicted and actual
  values — the regression equivalent of "how wrong were we," in the same conceptual role as
  accuracy for classification.
- **R² (R-squared)**: how much of the variance in `y` the model explains. 1.0 is a perfect fit;
  0.0 means the model does no better than always predicting the average `y`.

---

## 19. Unsupervised Learning Example — Clustering (No Labels Needed)

Everything so far had a `y` to learn from (**supervised learning**). Clustering is
**unsupervised** — there's no "correct answer," the model just finds structure in `X` alone.

```python
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

X, _ = make_blobs(n_samples=300, centers=3, random_state=42)   # 3 natural groups, no labels used

kmeans = KMeans(n_clusters=3, random_state=42)
kmeans.fit(X)                      # note: fit(X) only — no y

labels = kmeans.labels_            # which cluster (0, 1, or 2) each point was assigned to
centers = kmeans.cluster_centers_  # the (x, y) coordinates of each cluster's center
```

You choose `n_clusters` up front — the model doesn't "know" how many groups exist, it just
partitions the data into however many you ask for. Picking a good value for `n_clusters` is
itself a topic (e.g. the "elbow method") — worth knowing exists, not essential to start.

---

## 20. Saving and Loading a Trained Model

Training can be slow; you don't want to retrain every time you restart your program. sklearn
models are just Python objects, so you persist them with `joblib` (installed alongside
scikit-learn).

```python
import joblib

joblib.dump(model, "model.joblib")        # save
loaded_model = joblib.load("model.joblib")  # load later, in this or another script
loaded_model.predict(X_test)               # works exactly like the original
```

---

## 21. Common Pitfalls (Save Yourself Debugging Time)

| Pitfall | Why it's a problem | Fix |
|---|---|---|
| Fitting a scaler on all data before splitting | Leaks test-set information into training → overly optimistic scores | Split first, then `fit` scaler on `X_train` only |
| Using `.fit_transform()` on test data | Re-learns a different scale from test data instead of reusing train's | Use `.transform()` (no `fit`) on test/new data |
| Judging a model by accuracy alone on imbalanced data | A model predicting only the majority class can still look "accurate" | Check `classification_report` / confusion matrix too |
| Forgetting `random_state` | Results change every run, making bugs and comparisons hard to reproduce | Set `random_state` on split and model during development |
| Comparing models with a single train/test split | One split can be lucky/unlucky | Use `cross_val_score` for a fairer comparison |
| Calling `.predict()` before `.fit()` | Raises `NotFittedError` | Always `.fit()` first — obvious, but easy to hit while iterating in a notebook |
| Mismatched feature count/order between train and predict time | Silent wrong predictions or a shape error | Keep the same columns, in the same order, especially when using pandas DataFrames as `X` |

---

## 22. Where To Go From Here

At this point you have enough to: load or generate data, preprocess it correctly, train and
tune several model types (classification, regression, clustering), evaluate them properly, and
persist a trained model. Natural next steps once you want to go deeper:

- **Feature engineering** — creating better input features, handling missing values
  (`SimpleImputer`), datetime/text features.
- **`ColumnTransformer`** — apply different preprocessing to different columns of a pandas
  DataFrame in one step (e.g. scale numeric columns, one-hot-encode categorical columns).
- **Imbalanced classification** — techniques for when one class is rare (fraud detection,
  disease diagnosis).
- **Model interpretability** — `permutation_importance`, SHAP (separate library) for
  understanding *why* a model predicts what it does.
- **Beyond sklearn** — for deep learning (images, text, large-scale data), you'd move to
  PyTorch or TensorFlow; sklearn is intentionally scoped to classical ML.
