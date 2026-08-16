# Lesson 08 — Gradient Boosting & XGBoost

## Goal
Understand gradient boosting — the algorithm behind the majority of winning
solutions on structured/tabular data. XGBoost, LightGBM, and CatBoost all
implement this idea.

## Prerequisites
Lesson 07 — Decision Trees & Random Forests

## After This Lesson You Will Be Able To
- Explain boosting vs bagging at the algorithmic level
- Train an XGBoost model and tune the critical hyperparameters
- Understand why gradient boosting often outperforms random forests
- Know when to use XGBoost vs LightGBM vs CatBoost

---

## Bagging vs Boosting — The Core Difference

```
BAGGING (Random Forest)
  Build many trees IN PARALLEL on different data samples.
  Each tree is independent.
  Combine by averaging/voting.
  Goal: reduce variance.

BOOSTING
  Build trees SEQUENTIALLY.
  Each tree CORRECTS the errors of the previous trees.
  Combine by weighted sum.
  Goal: reduce bias.
```

Boosting is like a team where each new member focuses on the problems the
previous members got wrong.

---

## Gradient Boosting — The Algorithm

### Step-by-Step

```
1. Start with a simple prediction: ŷ₀ = mean(y)

2. Compute residuals: r₁ = y - ŷ₀
   (these are the errors — what the current model gets wrong)

3. Fit a shallow tree to the RESIDUALS (not the original target!)
   tree₁ learns to predict the errors

4. Update: ŷ₁ = ŷ₀ + lr × tree₁(x)
   (add a small correction in the right direction)

5. Compute new residuals: r₂ = y - ŷ₁
6. Fit tree₂ to r₂
7. Update: ŷ₂ = ŷ₁ + lr × tree₂(x)
8. Repeat for T trees
```

Each tree is correcting what all previous trees got wrong.
The learning rate `lr` controls how aggressively to correct.

### A Concrete Example

```
House true price: $400,000

Round 0: Predict mean = $350,000
         Residual = 400 - 350 = $50,000

Round 1: Tree 1 predicts residual $45,000
         New prediction: 350 + 0.1 × 45 = $354,500
         Residual = 400 - 354.5 = $45,500

Round 2: Tree 2 predicts residual $41,000
         New prediction: 354.5 + 0.1 × 41 = $358,600
         Residual = $41,400

...after 300 rounds: prediction ≈ $399,500 (very close!)
```

### Why "Gradient" Boosting?

The residuals `y - ŷ` are actually the **negative gradient of MSE loss**:
```
∂MSE/∂ŷ = -(y - ŷ)

So residuals = negative gradient direction.
Fitting a tree to residuals = gradient descent in function space.
This works for ANY differentiable loss — that's the "gradient" part.
```

### Hand-Computed Example — One Full Boosting Round, Every Number Shown

Four houses. y = [300, 340, 400, 460] ($k). Learning rate = 0.1.

```
Round 0 — initial prediction is the mean:
  ŷ₀ = mean(y) = (300+340+400+460)/4 = 1500/4 = 375.0  (same for all 4 houses)

Residuals (negative gradient of MSE, since -∂MSE/∂ŷ = y-ŷ):
  r₁ = y - ŷ₀ = [300-375, 340-375, 400-375, 460-375] = [-75, -35, 25, 85]

Fit tree₁ to residuals r₁ (say the tree splits on sqft, producing two leaves:
  LEFT leaf (houses 1,2, smaller sqft): leaf value = mean(-75,-35) = -55.0
  RIGHT leaf (houses 3,4, larger sqft): leaf value = mean(25,85) = 55.0

Update with learning rate 0.1:
  ŷ₁ = ŷ₀ + 0.1 * tree₁(x)
     house1: 375 + 0.1*(-55.0) = 375 - 5.5 = 369.5
     house2: 375 + 0.1*(-55.0) = 369.5
     house3: 375 + 0.1*(55.0)  = 375 + 5.5 = 380.5
     house4: 375 + 0.1*(55.0)  = 380.5

New residuals:
  r₂ = y - ŷ₁ = [300-369.5, 340-369.5, 400-380.5, 460-380.5]
     = [-69.5, -29.5, 19.5, 79.5]
```

Compare `r₁ = [-75,-35,25,85]` to `r₂ = [-69.5,-29.5,19.5,79.5]` — every residual
shrank by *exactly* 5.5 in magnitude toward zero (because `0.1 * 55.0 = 5.5` is
exactly what was subtracted from each). This is the mechanical proof that each
round nudges predictions in the residual's direction, scaled by the learning rate —
after enough rounds, residuals compress toward 0 for every point simultaneously
(house1 and house2 share a leaf so far, but later trees can split them apart using
other features).

### Deriving XGBoost's Actual Split Criterion (Second-Order / Newton Boosting)

The simplified "fit a tree to residuals" story above is exactly gradient boosting
with MSE loss. XGBoost generalizes this using a **second-order Taylor
approximation**, which is what makes it work efficiently for ANY loss (logistic,
ranking, custom) and is the actual mathematical content behind `reg_lambda` and the
"gain" formula reported by `get_score(importance_type='gain')`.

**Step 1 — Taylor-expand the loss around the current prediction.** For loss
`l(y, ŷ)`, define `g = ∂l/∂ŷ` (first derivative, the "gradient") and
`h = ∂²l/∂ŷ²` (second derivative, the "Hessian") at the current prediction. Adding a
new tree's output `f(x)` to the current prediction, the loss at the new prediction
is approximated by a second-order Taylor series:

```
l(y, ŷ + f(x)) ≈ l(y, ŷ) + g·f(x) + (1/2)h·f(x)²
```

For MSE, `l = (y-ŷ)²`, so `g = -2(y-ŷ)` and `h = 2` (constant!) — this is why plain
gradient boosting with MSE reduces to "fit the residual": the Hessian is a constant
that just rescales the learning rate, and the optimal correction is proportional to
the negative gradient (the residual), exactly matching the simple algorithm above.

**Step 2 — sum over all n examples, drop the constant `l(y,ŷ)` term (irrelevant to
optimizing f), and add the regularization term.** For a tree with T leaves, each
leaf j assigning constant value `w_j` to the examples that land there, and
regularization `Ω(f) = γT + (1/2)λΣw_j²`:

```
Objective ≈ Σᵢ[gᵢf(xᵢ) + (1/2)hᵢf(xᵢ)²] + γT + (1/2)λΣⱼw_j²
```

**Step 3 — group terms by leaf.** Let `Iⱼ` = set of examples in leaf j. Since every
example in leaf j has `f(xᵢ)=w_j` (the same constant), rewrite the sum leaf-by-leaf
and define `Gⱼ = Σᵢ∈Iⱼ gᵢ` and `Hⱼ = Σᵢ∈Iⱼ hᵢ` (sum of gradients/Hessians in that leaf):

```
Objective = Σⱼ[Gⱼw_j + (1/2)(Hⱼ+λ)w_j²] + γT
```

**Step 4 — minimize w.r.t. w_j by setting the derivative to zero** (this is a simple
quadratic in w_j, so calculus gives the closed form directly, exactly the same
"set gradient to zero" trick from the Normal Equation derivation in Lesson 06):

```
∂/∂w_j [Gⱼw_j + (1/2)(Hⱼ+λ)w_j²] = Gⱼ + (Hⱼ+λ)w_j = 0
→ w_j* = -Gⱼ / (Hⱼ+λ)
```

This is the **optimal leaf weight formula** — every leaf value XGBoost outputs is
literally this expression. Substituting back gives the optimal objective value for
a fixed tree structure, and the **gain** from a candidate split (parent → left+right
children) is:

```
Gain = (1/2)[GL²/(HL+λ) + GR²/(HR+λ) - (GL+GR)²/(HL+HR+λ)] - γ
```

This is exactly what `importance_type='gain'` sums across all splits that used a
feature. `λ` (reg_lambda) directly shrinks `w_j*` toward 0 by inflating the
denominator — this is precisely why increasing `reg_lambda` regularizes: with
λ=0, `w_j* = -Gⱼ/Hⱼ` (pure Newton step); with large λ, `w_j* → 0` regardless of Gⱼ.

### Hand-Computed Example — Optimal Leaf Weight With MSE (Verify the Formula)

Reuse the LEFT leaf from the boosting example above (houses 1,2 with residuals
r=[-75,-35] relative to ŷ₀=375). For MSE, `g = -2(y-ŷ) = -2r` and `h = 2` (constant):

```
house1: g1 = -2*(-75) = 150,  h1 = 2
house2: g2 = -2*(-35) = 70,   h2 = 2

G = g1+g2 = 220,  H = h1+h2 = 4

With λ=0 (no regularization):
  w* = -G/H = -220/4 = -55.0

Compare to the naive "mean of residuals" used earlier: mean(-75,-35) = -55.0
```

**Identical.** This confirms the general Newton-boosting formula `w* = -G/(H+λ)`
reduces exactly to "average the residuals" for MSE loss with λ=0 — the abstract
second-order machinery isn't a different algorithm, it's the general-loss version
of the same arithmetic, and the two must agree here as a sanity check.

Now with `λ=1.0` (regularized):

```
w* = -G/(H+λ) = -220/(4+1) = -220/5 = -44.0    (shrunk toward 0, from -55.0)
```

That's the mechanism of L2 regularization in gradient boosting — every leaf value
is pulled toward zero, proportional to how few examples/Hessian-mass support it
(a leaf with only 2 low-confidence examples gets shrunk more, relatively, than a
leaf with 2000 examples, because H scales with the number and confidence of
examples in the leaf).

### Degenerate Case — Near-Zero Hessian in Classification (Numerical Instability)

For logistic loss, `h = p(1-p)` where p is the predicted probability. When a model
becomes very confident (`p→0` or `p→1`), `h→0`. Consider a leaf where every example
already has `p=0.999` (the model is nearly certain, correctly):

```
h_i = p(1-p) = 0.999*0.001 = 0.000999   per example
With 3 such confident, correct examples in a leaf: H = 3*0.000999 = 0.002997

If regularization λ=1.0:
  w* = -G/(H+λ) = -G/(0.002997+1) ≈ -G/1.003   (λ dominates — H is negligible)

If λ=0 (no regularization) and G happens to be small but nonzero (say G=-0.001,
i.e. the leaf is very slightly miscalibrated):
  w* = -(-0.001)/0.002997 = 0.334    ← a LARGE leaf correction from a TINY gradient,
                                        because we're dividing by a near-zero Hessian
```

This is the exact mechanism behind why unregularized gradient boosting on
classification tasks with highly-separable data can produce wild, oscillating leaf
values late in training (the same divergence-to-infinity failure mode as
unregularized logistic regression on separable data, Lesson 06, but here it shows
up leaf-by-leaf rather than globally) — small numerical noise in G, divided by a
vanishingly small H, produces disproportionately large corrections. This is exactly
why `reg_lambda` defaults to 1.0 (not 0) in XGBoost, and why `min_child_weight`
(a minimum threshold on H, not just sample count) exists as a hyperparameter — it
directly guards against this near-zero-Hessian blowup by refusing to create a leaf
whose Hⱼ is below the threshold.

---

## XGBoost in Practice

```python
import xgboost as xgb
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.datasets import make_regression
from sklearn.metrics import mean_squared_error
import numpy as np

X, y = make_regression(n_samples=5000, n_features=20, noise=20, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = xgb.XGBRegressor(
    n_estimators=300,        # number of trees
    max_depth=6,             # depth of each tree
    learning_rate=0.1,       # shrinkage rate
    subsample=0.8,           # fraction of samples per tree (like bagging)
    colsample_bytree=0.8,    # fraction of features per tree (like RF)
    reg_alpha=0.1,           # L1 regularization on weights
    reg_lambda=1.0,          # L2 regularization on weights
    n_jobs=-1,
    random_state=42
)

model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    early_stopping_rounds=20,   # stop if val loss doesn't improve for 20 rounds
    verbose=False
)

y_pred = model.predict(X_test)
rmse = mean_squared_error(y_test, y_pred, squared=False)
print(f"RMSE: {rmse:.3f}")
print(f"Best iteration: {model.best_iteration}")
```

### Early Stopping — Critical for Preventing Overfitting

```python
model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    early_stopping_rounds=50,
    verbose=10   # print every 10 rounds
)

# XGBoost stops training when validation loss hasn't improved for 50 rounds.
# Uses the best model automatically.
# This removes the need to hand-tune n_estimators.
```

---

## The Key Hyperparameters Explained

```
n_estimators (100–2000)
  Number of trees. More trees = better (with early stopping to prevent overfit).
  With early stopping: set high (1000+) and let XGBoost decide when to stop.

learning_rate (0.01–0.3)
  Step size at each boosting round.
  Lower lr = more trees needed, but often better generalization.
  Low lr (0.01) + many trees (1000) often beats high lr (0.1) + few trees (100).
  Rule: lower lr → increase n_estimators proportionally.

max_depth (3–10)
  Depth of each individual tree.
  Deeper trees = more complex patterns, more overfit risk.
  Default 6 is usually fine. Try 3-8.

subsample (0.5–1.0)
  Fraction of training samples used per tree (like bagging).
  Lower = more regularization. Default 1.0. Try 0.8.

colsample_bytree (0.5–1.0)
  Fraction of features used per tree.
  Lower = more regularization. Default 1.0. Try 0.8.

min_child_weight (1–10)
  Minimum sum of instance weights in a child node.
  Higher = more regularization. Controls overfitting on rare classes/values.

reg_alpha (L1), reg_lambda (L2)
  L1/L2 regularization on leaf weights.
  Helps prevent overfitting, especially with many features.
```

### Hyperparameter Tuning Strategy

```python
from sklearn.model_selection import RandomizedSearchCV

param_grid = {
    'n_estimators': [200, 500, 1000],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.05, 0.1],
    'subsample': [0.7, 0.8, 0.9],
    'colsample_bytree': [0.7, 0.8, 0.9],
    'min_child_weight': [1, 3, 5],
}

search = RandomizedSearchCV(
    xgb.XGBRegressor(n_jobs=-1),
    param_grid,
    n_iter=50,          # try 50 random combinations
    cv=5,               # 5-fold cross-validation
    scoring='neg_root_mean_squared_error',
    n_jobs=-1,
    random_state=42
)
search.fit(X_train, y_train)
print(search.best_params_)
```

---

## XGBoost vs LightGBM vs CatBoost

All three implement gradient boosting. The differences:

| | XGBoost | LightGBM | CatBoost |
|---|---|---|---|
| Speed | Medium | Fast | Medium |
| Memory | Medium | Low | Medium |
| Categorical features | Manual encoding needed | `categorical_feature` param | Native, no encoding |
| Best for | General use | Large datasets | Datasets with many categoricals |
| GPU support | ✅ | ✅ | ✅ |
| Popularity | Most common | Fastest | Best for categoricals |

```python
# LightGBM — faster, lower memory, works well on large datasets
import lightgbm as lgb

lgb_model = lgb.LGBMRegressor(
    n_estimators=1000,
    learning_rate=0.05,
    num_leaves=63,        # controls complexity instead of max_depth
    n_jobs=-1
)
lgb_model.fit(X_train, y_train,
              eval_set=[(X_test, y_test)],
              callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)])
```

---

## Feature Importance in Gradient Boosting

```python
import pandas as pd
import matplotlib.pyplot as plt

# Three types of importance:
# 'weight'   — how many times a feature is used for splitting
# 'gain'     — average gain when feature is used for splitting (most informative)
# 'cover'    — how many samples a feature covers when used for splitting

importance_gain = model.get_booster().get_score(importance_type='gain')
importance_series = pd.Series(importance_gain).sort_values(ascending=False)
importance_series.head(15).plot.bar(figsize=(12, 4))
plt.title("Feature Importance (Gain)")
plt.tight_layout()
```

---

## When Gradient Boosting Beats Random Forests

```
Gradient Boosting wins when:
  - You can spend time tuning hyperparameters
  - Training time is acceptable
  - Dataset has many informative features
  - Ensemble of corrections is better than ensemble of independent models

Random Forest wins when:
  - You want a strong out-of-the-box model (less tuning)
  - Faster training time matters
  - Dataset is smaller
  - You want OOB score for free validation
```

**Practical tip:** XGBoost/LightGBM is almost always worth trying for tabular data.
It wins more Kaggle competitions than any other algorithm family for structured data.

---

## Failure Modes & Production War Stories

**1. Training loss reached 0.0003 while validation AUC quietly dropped from 0.89 to
0.84 between rounds 200 and 800 — overfitting hidden because `verbose=False`
suppressed the warning signs.** A model trained with `n_estimators=1000`,
`learning_rate=0.1`, and NO early stopping ran the full 1000 rounds regardless of
validation performance. Training loss (always monotonically decreasing by
construction, since each tree explicitly targets remaining residuals) looked
perfect, but the model that got deployed was the round-1000 model, not the
round-200 model where validation AUC actually peaked. Diagnosed by re-plotting
`eval_set` history after the fact — the AUC curve on the validation fold showed a
clear peak at round ~210 and gradual decline afterward. Fix: always pass
`early_stopping_rounds` and use `model.best_iteration`, never assume more rounds
is free; a leftover monitoring dashboard that only tracked training loss (which
looked flawless) had been giving false confidence for weeks.

**2. Switching from `max_depth=6` to `max_depth=10` improved training AUC from 0.91
to 0.99 but validation AUC dropped from 0.87 to 0.79 — a textbook overfit made
worse by boosting's sequential structure.** Unlike random forests, where deeper
individual trees are partially offset by averaging across independent bootstrap
samples, gradient boosting trees are fit sequentially to residuals of an already
close-to-training-data-fit model — deeper trees at each round can fit noise in
the residuals directly, and because each subsequent round builds on that noise-fit,
the errors compound rather than average out. Diagnosed by the classic training-vs-
validation gap growing monotonically with depth in a small grid search
({3,4,6,8,10} depths, each showing increasing train AUC but validation AUC peaking
at depth 4). Fix: reverted to `max_depth=4`, added `min_child_weight=5`, and this
combination alone closed most of the gap (validation AUC 0.87 → 0.885).

**3. A model trained on a dataset with a single mislabeled row (a $50k house
mistakenly entered as $50,000,000) had its top split dominated by trying to explain
that one point, distorting every downstream tree.** Because gradient boosting fits
the residual directly, and MSE's gradient `g=-2(y-ŷ)` scales linearly with the
error, that one row generated a gradient roughly 1000× larger than any other row's
(`g ≈ -2*(50,000,000-350,000) ≈ -99,300,000` vs typical `g` values in the
thousands) — early trees devoted substantial split capacity to isolating that one
outlier into its own leaf, at the expense of learning the real pattern in the other
9,999 rows. Diagnosed by checking `get_score(importance_type='gain')` and noticing
one feature (a nearly-unique ID-like column that happened to isolate the outlier
row) ranked implausibly high, plus visually inspecting the residual distribution
for a single extreme outlier (>50 standard deviations from the mean). Fix: outlier
detection/removal before training, and switching the loss to a robust alternative
(`objective='reg:pseudohubererror'` in XGBoost) which caps the gradient magnitude
for large errors exactly the way Huber loss does in Lesson 05.

**4. `colsample_bytree=1.0` (default no feature subsampling) combined with 3
near-duplicate leaked features caused a fraud model to reach 0.995 AUC offline and
0.61 AUC in production, with no early-stopping warning because the leak was present
in BOTH train and validation splits (drawn from the same historical dataset).**
The three duplicated columns were all downstream artifacts of the fraud label
itself (e.g., "was this transaction reversed," computed AFTER the fraud
investigation concluded — a classic target leak). Because it appeared in both the
training data and the validation split used for early stopping, early stopping
provided zero protection — the validation AUC looked amazing right alongside the
leaked feature's implausibly high gain score. Diagnosed only when a fully
time-separated backtest (data from a period strictly after the label-generation
process for the training window) was run, at which point AUC collapsed. Fix: any
validation split drawn from the same generative process as a leak will not catch
it — the only defense is auditing feature provenance/timing, not just splitting
data differently.

**5. LightGBM's leaf-wise growth strategy produced a much deeper, narrower tree
than XGBoost's level-wise growth at the same `n_estimators`, causing a surprising
overfit when hyperparameters were copy-pasted between the two libraries without
translation.** A team tuned `max_depth=8` extensively for XGBoost (level-wise: all
nodes at a given depth are split before moving deeper, bounding total leaves to
`2^max_depth`), then reused `max_depth=8` for LightGBM (leaf-wise: always splits
the single highest-gain leaf next, regardless of depth, so it can produce far more
leaves at "depth 8" than the level-wise equivalent, effectively a much more
expressive/overfit-prone tree per round). Diagnosed by comparing the actual number
of leaves produced (`booster_.trees_to_dataframe()` in LightGBM showed >200 leaves
at max_depth=8 versus XGBoost's bounded ≤256 but typically far fewer with early
stopping) alongside a train/validation AUC gap nearly double XGBoost's at
"equivalent" settings. Fix: for LightGBM, tune `num_leaves` directly (its actual
complexity-control knob) rather than treating `max_depth` as the primary lever —
a commonly cited rule of thumb is `num_leaves < 2^max_depth` to keep the two
libraries' effective capacity comparable.

---

## Interview-Level Drills

**Q1. Derive the optimal leaf weight formula `w* = -G/(H+λ)` from the regularized
XGBoost objective, and explain what happens to it in the limit λ→∞.**

**Answer:** (Full derivation given above.) Starting from the per-leaf objective
`Gw + (1/2)(H+λ)w²`, differentiate w.r.t. w and set to zero: `G + (H+λ)w = 0`, so
`w* = -G/(H+λ)`. As `λ→∞`, the denominator grows unboundedly while the numerator G
stays fixed, so `w* → 0` — infinite regularization forces every leaf to predict
zero correction regardless of the gradient signal, which (for an additive boosting
model) means the ensemble's prediction collapses to just the initial base score,
i.e. maximal underfitting. This confirms λ behaves exactly like a ridge penalty:
a smooth dial between "trust the leaf's local gradient signal completely" (λ=0) and
"ignore it entirely" (λ→∞).

**Q2. Why does gradient boosting typically require MORE careful hyperparameter
tuning than random forests, in terms of the actual failure mechanism (not just
"it's more sensitive")?**

**Answer:** Random forest trees are built independently and in parallel — an
individual overfit tree's noise-fitting is diluted by averaging with other,
differently-noisy trees, and the variance-floor derivation (Lesson 07) shows the
ensemble's variance is bounded regardless of how deep any single tree grows.
Gradient boosting trees are built sequentially, each one fitting the residual of
the CURRENT ensemble — there is no averaging-out mechanism; a bad, noise-fitting
tree at round 50 permanently changes the residuals that every subsequent tree
targets, and errors can compound rather than cancel. This structural difference
(independent-then-average vs. sequential-and-compounding) is the actual mechanism,
not just an empirical folk observation, for why max_depth, learning_rate, and
regularization all require more careful joint tuning in boosting.

**Q3. What's the first thing you'd check if an XGBoost model's `best_iteration`
after early stopping is suspiciously low (e.g. 8, when `n_estimators=1000`)?**

**Answer:** First check the learning rate — a `best_iteration` of 8 with default-ish
settings strongly suggests `learning_rate` is too high (each round makes an
oversized correction, so the model reaches its best achievable validation loss in
very few rounds and then immediately starts overfitting/oscillating). Verify by
plotting the eval_set loss curve: if it drops sharply then rises just as sharply
after round 8, that confirms an overshooting learning rate rather than a
genuinely-simple dataset. Second check: whether `early_stopping_rounds` is set too
low relative to natural round-to-round noise in a small validation set — with a
tiny validation set, single-round AUC fluctuations can look like "no improvement"
prematurely; increasing validation set size or using CV-based early stopping is the
fix in that case. Distinguish the two by checking the magnitude of round-to-round
validation loss swings (large, systematic swings → learning rate; small, noisy
swings on a tiny val set → early_stopping_rounds too aggressive).

**Q4. Derive why, for MSE loss specifically, the general second-order XGBoost
framework produces IDENTICAL leaf values to naive first-order "fit the mean
residual" gradient boosting — and explain why this equivalence breaks for logistic
loss.**

**Answer:** For MSE, `l=(y-ŷ)²`, so `g=-2(y-ŷ)` and — critically — `h=2`, a
CONSTANT independent of ŷ or the individual example. Substituting into
`w*=-G/(H+λ)` with λ=0: `w* = -Σgᵢ/Σhᵢ = -Σ(-2(yᵢ-ŷᵢ))/(2n) = Σ(yᵢ-ŷᵢ)/n =
mean(residuals)` — exactly the naive average. This equivalence holds only because h
is constant and cancels cleanly. For logistic loss, `h=p(1-p)` VARIES per example
(as shown in the near-zero-Hessian degenerate case above) — examples where the
model is already confident (p near 0 or 1) contribute much less "weight" (H) to the
leaf average than examples where the model is uncertain (p near 0.5, where
h=0.25 is maximal). So for logistic loss, the optimal leaf value is a
Hessian-weighted average of gradients, not a plain average of residuals — the
extra machinery is doing real, necessary work, not just generalizing notation.

**Q5. A colleague wants to use `learning_rate=1.0` with `n_estimators=10` to "save
training time" versus the standard `learning_rate=0.05` with `n_estimators=1000`.
What breaks, concretely?**

**Answer:** With `lr=1.0`, each tree's full, unshrunk correction is added — this
is equivalent to plain (unregularized-by-shrinkage) sequential residual fitting,
which converges to the training data extremely fast (within a handful of rounds,
matching the low `best_iteration` symptom in Q3) but has no mechanism to average
out any single tree's overfit noise, since there's no repeated, small-step
refinement across many trees to smooth over individual trees' mistakes — it's the
boosting analogue of taking one enormous, unregularized gradient descent step
instead of many small ones (Lesson 05's "learning rate too high" failure mode,
transplanted into function space). Empirically this shows up as a large
train/validation gap after just 5-10 rounds, versus the smoothly-converging
validation curve typical of low-lr/high-n_estimators runs. The "time saved" is real
(10 rounds vs 1000) but the accuracy trade-off is usually far worse than the time
saved is worth, since boosting rounds are cheap relative to the accuracy lost.

---

## Summary

- Boosting: sequential trees, each correcting previous errors — a structural
  difference from bagging's independent-and-averaged trees, which is why boosting
  has no variance-cancellation floor to fall back on when individual trees overfit.
- Gradient boosting: fit each tree to the gradient (residuals) of the loss; XGBoost
  formalizes this with a second-order Taylor expansion, yielding the closed-form
  optimal leaf weight `w* = -G/(H+λ)`, which reduces exactly to "mean of residuals"
  for MSE (constant Hessian) but becomes a Hessian-weighted average for other losses.
- XGBoost: leading implementation with regularization and GPU support.
- Key hyperparameters: n_estimators, max_depth, learning_rate, subsample; `reg_lambda`
  and `min_child_weight` directly guard against near-zero-Hessian leaf-weight blowup.
- Early stopping: essential — training loss is monotonically decreasing by
  construction and cannot be used to detect overfitting; only validation loss can.
- LightGBM for speed (leaf-wise growth — tune `num_leaves`, not `max_depth`),
  CatBoost for categorical-heavy data.

---

## Check Your Understanding — Q&A

### Q1. Why does a lower learning rate in XGBoost usually improve generalization?

**Answer:** Lower learning rate makes smaller corrections at each step — the model
learns more gradually, requiring more trees but being less likely to overfit to any
single data pattern. Analogous to taking smaller gradient descent steps: you're less
likely to overshoot and more likely to find a smooth minimum. With early stopping,
the model automatically uses as many trees as needed, so there's little downside to
using a small learning rate.

---

### Q2. If your XGBoost model overfits (train RMSE 1.2, test RMSE 3.8), which hyperparameters would you tune first?

**Answer:** In order: (1) Lower `max_depth` (3-4 instead of 6+) — the most effective
regularization. (2) Lower `subsample` and `colsample_bytree` to 0.7-0.8. (3) Increase
`min_child_weight` to 3-5. (4) Add L1/L2 regularization via `reg_alpha`/`reg_lambda`.
(5) Lower `learning_rate` and increase `n_estimators`. These reduce the model's
ability to memorize training data noise.

---

### Q3. Why does early stopping use a separate validation set, not the training set?

**Answer:** The training loss always decreases as you add more trees — by definition,
each new tree is fitted to reduce training residuals. You can't use training loss to
decide when to stop; it never goes up. Validation loss reflects generalization — it
decreases initially then increases when the model starts overfitting. Early stopping
monitors validation loss and stops when it stops improving, finding the generalization-optimal
number of trees.

---

### Q4. What is the difference between the 'gain' and 'weight' feature importance in XGBoost?

**Answer:** 'Weight' counts how many times a feature appears as a split point across all trees —
biased toward features with many possible split values (high cardinality features).
'Gain' measures the average improvement in loss each time a feature is used for splitting —
more meaningful, reflects actual contribution to accuracy. Always prefer 'gain' for
understanding which features are most impactful. Permutation importance (shuffle feature,
measure accuracy drop) is another unbiased alternative.

---

## Hands-On Practice Tasks

### Task 1 — XGBoost on Real Tabular Data (Pima Diabetes)

```python
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score, classification_report
import matplotlib.pyplot as plt

# Load Pima Indians Diabetes dataset
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
cols = ['pregnancies','glucose','blood_pressure','skin_thickness','insulin','bmi','pedigree','age','outcome']
df = pd.read_csv(url, names=cols)

print(df.describe())
print(f"\nClass balance: {df['outcome'].value_counts(normalize=True).round(3).to_dict()}")

X = df.drop('outcome', axis=1)
y = df['outcome']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# XGBoost with early stopping
model = xgb.XGBClassifier(
    n_estimators=500,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=3,
    use_label_encoder=False,
    eval_metric='auc',
    n_jobs=-1,
    random_state=42
)

model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    early_stopping_rounds=30,
    verbose=50
)

y_proba = model.predict_proba(X_test)[:, 1]
y_pred  = model.predict(X_test)

print(f"\nTest AUC: {roc_auc_score(y_test, y_proba):.4f}")
print(f"Stopped at round: {model.best_iteration}")
print(classification_report(y_test, y_pred))

# Feature importance
xgb.plot_importance(model, importance_type='gain', max_num_features=8)
plt.tight_layout()
plt.savefig('xgb_importance.png', dpi=100, bbox_inches='tight')

# CHALLENGE: try learning_rate=0.3 vs 0.01. How does it change best_iteration?
# CHALLENGE: try max_depth=2 vs 10. What do you see in train vs test AUC?
```

---

### Task 2 — Compare XGBoost vs LightGBM on a Large Dataset

```python
import time
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import xgboost as xgb
import lightgbm as lgb

# Large dataset to see speed difference
X, y = make_classification(n_samples=100000, n_features=50, n_informative=20, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

results = {}

# XGBoost
start = time.time()
xgb_model = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                                 eval_metric='auc', n_jobs=-1, random_state=42)
xgb_model.fit(X_train, y_train, eval_set=[(X_test, y_test)],
               early_stopping_rounds=20, verbose=False)
results['XGBoost'] = {'time': time.time()-start, 'auc': roc_auc_score(y_test, xgb_model.predict_proba(X_test)[:,1])}

# LightGBM
start = time.time()
lgb_model = lgb.LGBMClassifier(n_estimators=500, num_leaves=63, learning_rate=0.05,
                                  n_jobs=-1, random_state=42, verbose=-1)
lgb_model.fit(X_train, y_train,
               eval_set=[(X_test, y_test)],
               callbacks=[lgb.early_stopping(20), lgb.log_evaluation(-1)])
results['LightGBM'] = {'time': time.time()-start, 'auc': roc_auc_score(y_test, lgb_model.predict_proba(X_test)[:,1])}

for name, r in results.items():
    print(f"{name}: AUC={r['auc']:.4f}, Time={r['time']:.1f}s")

# LightGBM is typically 3-5x faster with similar AUC
```

---

## What Top 1% Engineers Know

**1. Always use early stopping — it removes n_estimators from your tuning list.**
Set n_estimators=2000 (or more), use eval_set + early_stopping_rounds=50. XGBoost finds the
optimal number of trees automatically. Without early stopping, you're guessing at n_estimators.

**2. Gradient boosting is sensitive to data quality in a way random forests are not.**
Outliers, mislabeled examples, and noisy features hurt gradient boosting more than random forests.
Always do EDA and data cleaning before gradient boosting. Garbage in → garbage out, more so here.

**3. Learning rate + n_estimators are coupled. More trees → lower lr needed.**
If you lower lr from 0.1 to 0.01, increase n_estimators by 10× (and rely on early stopping
to find the right amount). Low lr + many trees is almost always better than high lr + few trees.
