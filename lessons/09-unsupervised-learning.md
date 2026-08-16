# Lesson 09 — Unsupervised Learning: Clustering & Dimensionality Reduction

## Goal
Learn to find hidden structure in unlabeled data. Clustering segments data into
groups. PCA compresses data while preserving its essential structure. Both are
used constantly in production.

## Prerequisites
Lesson 08 — Gradient Boosting

## After This Lesson You Will Be Able To
- Apply K-Means and understand its limitations
- Choose the right number of clusters using the Elbow method and Silhouette score
- Apply PCA for dimensionality reduction and visualization
- Understand when to use UMAP vs PCA vs t-SNE

---

## Why Unsupervised Learning?

You don't always have labels:
- "Segment our customers into groups" — no pre-defined groups exist
- "Detect anomalies in server logs" — no labeled anomalies to train on
- "Compress 1000 features to 10 for visualization" — no label guides compression
- "Find similar documents" — no pre-labeled similarity scores

Unsupervised learning discovers structure from the data itself.

---

## K-Means Clustering

### The Algorithm

K-Means partitions data into K clusters by minimizing within-cluster variance.

```
ALGORITHM:
1. Initialize K cluster centers randomly
2. Assign each point to its nearest center
3. Move each center to the mean of its assigned points
4. Repeat steps 2-3 until assignments stop changing

OBJECTIVE (minimize):
  Sum of squared distances from each point to its cluster center
  = "Within-cluster sum of squares" (WCSS / inertia)
```

### Watch K-Means Converge, By Hand

Four points, K=2, no library involved — just distance and averaging:

```
Points:  A=(1,1)  B=(1,2)  C=(8,8)  D=(9,9)
Initial centers: c1=(1,1)   c2=(9,9)   (picked arbitrarily to start)

ITERATION 1 — assign each point to its nearest center (Euclidean distance):
  A: dist(A,c1)=0.00   dist(A,c2)=11.31   → assign to c1
  B: dist(B,c1)=1.00   dist(B,c2)=10.63   → assign to c1
  C: dist(C,c1)=9.90   dist(C,c2)=1.41    → assign to c2
  D: dist(D,c1)=11.31  dist(D,c2)=0.00    → assign to c2

  Recompute centers as the MEAN of each group:
  c1_new = mean(A,B) = ((1+1)/2, (1+2)/2) = (1.0, 1.5)
  c2_new = mean(C,D) = ((8+9)/2, (8+9)/2) = (8.5, 8.5)

ITERATION 2 — re-check assignments against the new centers:
  A,B are still closest to c1_new; C,D are still closest to c2_new.
  Assignments didn't change → CONVERGED.

Final: cluster 1 = {A, B} centered at (1.0, 1.5)
       cluster 2 = {C, D} centered at (8.5, 8.5)
       WCSS = (dist(A,c1)² + dist(B,c1)²) + (dist(C,c2)² + dist(D,c2)²) = 0.5 + 1.0 = 1.5
```

That's the entire algorithm: assign, average, repeat until nothing moves. `KMeans.fit()`
below does exactly this loop, just for hundreds of points across many dimensions at once.

### Deriving Why "Average" Is the Right Update (Not a Heuristic)

Step 3 of the algorithm says "move each center to the mean of its assigned points."
This isn't a convenient heuristic — it's the exact calculus-derived minimizer of
WCSS for a FIXED assignment. Derive it:

**Setup.** For cluster k with assigned points `{x₁,...,x_m}`, the contribution to
WCSS from this cluster is `f(c) = Σᵢ‖xᵢ - c‖² = Σᵢ Σ_d (xᵢ_d - c_d)²` (sum over m
points and over each dimension d). We want the center c that minimizes this.

**Step 1 — take the derivative w.r.t. one coordinate c_d and set to zero.**

```
∂f/∂c_d = Σᵢ 2(xᵢ_d - c_d)(-1) = -2 Σᵢ(xᵢ_d - c_d)

Set to zero: Σᵢ(xᵢ_d - c_d) = 0
           → Σᵢxᵢ_d = Σᵢc_d = m·c_d           (c_d is constant across the sum)
           → c_d = (1/m)Σᵢxᵢ_d = mean of that coordinate
```

**Step 2 — verify it's a minimum, not a maximum.** The second derivative
`∂²f/∂c_d² = 2m > 0` for any m>0, confirming f is convex in c_d and this critical
point is the global minimum (not a saddle or maximum). So the arithmetic mean is
*provably* the unique point minimizing total squared distance to a fixed set of
points — this is why Step 3 uses the mean and not, say, the median (which would
minimize sum of *absolute* distances instead, a different objective).

**Step 3 — why the full algorithm (assign, then average, repeat) always converges.**
Each of the two steps can only decrease or hold WCSS constant, never increase it:
reassigning each point to its nearest center can only decrease (or tie) the total
distance (by definition of "nearest"), and recomputing centers as means can only
decrease (or tie) WCSS for the current assignment (just derived above). WCSS is
bounded below by 0, and it's monotonically non-increasing across a sequence of
non-negative numbers — by the monotone convergence theorem, it must converge to
some fixed value. In practice, since there are only finitely many possible
assignments of n points to K clusters, the algorithm terminates in finitely many
steps (it cannot decrease forever, and can't strictly decrease infinitely often
among finitely many discrete states) rather than merely converging in the limit.

**Important caveat:** this only proves convergence to *a* local minimum, not the
global minimum of WCSS. This is exactly why `n_init=10` matters — different random
initializations descend into different local minima, and sklearn keeps whichever
run reached the lowest final WCSS.

### Degenerate Case — Empty Cluster and Near-Duplicate Initial Centers

Two bad initializations that break a naive implementation:

**Empty cluster.** Suppose K=3 but two initial centers land extremely close
together, both near a dense region, while the third lands far away with no nearby
points:

```
Initial centers: c1=(0,0), c2=(0.01,0.01), c3=(100,100)
Data: 20 points clustered tightly around (0,0), zero points anywhere near (100,100)

Assignment step: EVERY point is closer to c1 or c2 (both near the data) than to
c3 (far away) → cluster 3 gets ZERO points assigned.

Update step: c3_new = mean of ZERO points → undefined (0/0 division)!
```

A naive from-scratch implementation crashes here (`ZeroDivisionError` or `NaN`
propagation). sklearn's production implementation handles this by re-seeding the
empty cluster's center to the point currently contributing the most to WCSS (the
worst-fit point among all clusters), guaranteeing every cluster has at least one
point after re-seeding. This is precisely why relying on a single K-Means run
(`n_init=1`) is risky — a bad draw can produce degenerate, empty, or nearly-empty
clusters that a good draw would have avoided entirely; `n_init=10` doesn't just
find a better optimum, it also hedges against pathological initializations like
this one.

**Near-duplicate centers (slow convergence, not wrong convergence).** If c1 and
c2 both start inside the same true cluster, they initially split that cluster's
points roughly in half between them, while a genuinely distinct cluster elsewhere
in the data gets none of c1/c2's attention until later iterations reshuffle
things — this doesn't crash, but requires more iterations to "unscramble," and can
occasionally converge to a locally-optimal-but-globally-wrong solution (e.g. one
true cluster gets split into two, while two true clusters get merged into one) —
diagnosable by checking whether silhouette score is unexpectedly low for the
"right" K chosen via the elbow method, a strong hint that a bad local optimum was
reached and a rerun with a different seed is warranted.

```python
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_blobs
import numpy as np
import matplotlib.pyplot as plt

# Generate sample data
X, _ = make_blobs(n_samples=300, centers=4, random_state=42, cluster_std=1.5)

# Always scale before clustering
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# K-Means with K=4
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
labels = kmeans.fit_predict(X_scaled)

print(f"Inertia (WCSS): {kmeans.inertia_:.2f}")
print(f"Cluster sizes: {np.bincount(labels)}")
print(f"Cluster centers shape: {kmeans.cluster_centers_.shape}")
```

### Choosing K — The Elbow Method

```python
inertias = []
K_range = range(1, 11)

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

# Plot: look for the "elbow" where inertia stops dropping fast
plt.plot(K_range, inertias, 'bo-')
plt.xlabel("K (number of clusters)")
plt.ylabel("Inertia (WCSS)")
plt.title("Elbow Method for Optimal K")
# The elbow at K=4 suggests 4 is the right number
```

### Silhouette Score — More Rigorous K Selection

```python
from sklearn.metrics import silhouette_score

scores = []
for k in range(2, 11):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    scores.append(score)
    print(f"K={k}: silhouette={score:.3f}")

# Silhouette score ∈ [-1, 1]:
#   1.0  → points are perfectly in their cluster, far from others
#   0.0  → points are on the boundary between clusters
#  -1.0  → points are in the wrong cluster
# Choose K with the highest silhouette score.
```

### K-Means Limitations

```
1. ASSUMES SPHERICAL CLUSTERS
   K-Means minimizes Euclidean distance → assumes round clusters.
   Elongated, curved, or unequal-sized clusters → poor results.

2. SENSITIVE TO SCALE
   Features on different scales dominate the distance.
   → Always normalize before K-Means.

3. SENSITIVE TO INITIALIZATION
   Different random starts → different results.
   → Use n_init=10+ to run multiple times, keep the best.

4. K MUST BE SPECIFIED
   You must choose K in advance.
   → Use Elbow + Silhouette to guide the choice.

5. OUTLIERS DISTORT CLUSTER CENTERS
   → Consider K-Medoids or DBSCAN for outlier-robust clustering.
```

### DBSCAN — Density-Based Alternative

```python
from sklearn.cluster import DBSCAN

# DBSCAN does NOT require specifying K
# It finds clusters as dense regions, separated by sparse regions
# Points in sparse regions are labeled as noise (-1)

dbscan = DBSCAN(
    eps=0.5,        # neighborhood radius
    min_samples=5   # min points to form a dense region
)
labels = dbscan.fit_predict(X_scaled)

n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_noise = np.sum(labels == -1)
print(f"Clusters found: {n_clusters}")
print(f"Noise points: {n_noise}")
# DBSCAN can find arbitrary-shaped clusters and identifies outliers
```

---

## Dimensionality Reduction

High-dimensional data is hard to visualize, analyze, and train on.
Dimensionality reduction compresses to fewer dimensions while preserving structure.

```
Original: 784 features (28×28 pixel image)
→ PCA reduces to 50 dimensions: preserves 95% of variance
→ Training is faster, less memory, often better generalization

Original: 10,000 features (word frequencies)
→ PCA to 100: captures dominant topics, removes noise
```

---

## Principal Component Analysis (PCA)

### Intuition

PCA finds the directions in which the data varies the most (principal components),
then projects data onto those directions.

```
DATA IN 2D:
  ●  ●                The data is elongated along a diagonal direction.
   ●●● ●              PCA finds that direction (PC1) and the perpendicular (PC2).
    ●●●●              By keeping only PC1, you go from 2D → 1D with minimal info loss.
     ●●●
      ● ●

PC1 (most variance): ↗ direction along the elongation
PC2 (second most):   ↗ direction perpendicular to PC1
```

### Where PC1 and PC2 Actually Come From: Eigenvectors of the Covariance Matrix

"Directions of maximum variance" is precise math, not a hand-wave — it's the
**eigenvectors of the covariance matrix**. Here's the full derivation on four
tiny points, small enough to do with a calculator.

```
Data (already centered to mean zero): (-2,-2), (-1,-1), (1,1), (2,2)
Notice: every point satisfies x = y — they sit exactly on one diagonal line.

STEP 1 — covariance matrix: Cov = (1/(n-1)) · XᵀX
  Σx_i² = 4+1+1+4 = 10        Σx_i·y_i = 4+1+1+4 = 10        Σy_i² = 4+1+1+4 = 10

  Cov = (1/3) · [[10, 10],      = [[3.33, 3.33],
                 [10, 10]]         [3.33, 3.33]]

STEP 2 — eigenvalues (solve det(Cov - λI) = 0)
  For a matrix [[a,a],[a,a]]: eigenvalues are λ₁ = 2a = 6.67 and λ₂ = 0

STEP 3 — eigenvectors (solve (Cov - λI)v = 0 for each λ)
  λ₁=6.67 → eigenvector v₁ = (1,1)/√2   ← PC1: points exactly along the data's diagonal
  λ₂=0    → eigenvector v₂ = (1,-1)/√2  ← PC2: perpendicular, ZERO variance this way

STEP 4 — variance explained
  explained_variance_ratio = λ₁ / (λ₁+λ₂) = 6.67 / 6.67 = 100%
```

**This is the "aha":** because these four points happen to lie perfectly on a
line, one eigenvalue is exactly zero — there is *no* information in the PC2
direction, so PCA can drop it and lose *nothing*. Real datasets are noisier
(PC2's eigenvalue won't be exactly 0), but the mechanism is identical: PCA
literally is eigendecomposition of the covariance matrix, and
`explained_variance_ratio_` in the code below is just `λᵢ / Σλ` computed for you.

### Deriving Eigenvectors From the Optimization Problem (Not Just Asserting Them)

The claim "PC1 is the eigenvector of the covariance matrix with the largest
eigenvalue" is usually stated, not derived. Derive it via Lagrange multipliers —
the actual optimization PCA is solving.

**The problem statement.** Find a unit vector w (‖w‖=1) such that projecting the
(centered) data onto w maximizes the variance of the projection. The projection of
point xᵢ onto direction w is the scalar `xᵢ·w`. The variance of these projections
across all n points is:

```
Var(Xw) = (1/n)Σᵢ(xᵢ·w)² = (1/n)(Xw)ᵀ(Xw) = wᵀ[(1/n)XᵀX]w = wᵀ·Cov·w
```

(using `Cov = (1/n)XᵀX` for centered X, dropping the n-1 vs n distinction here for
clarity — sklearn uses n-1).

**Step 1 — set up the constrained optimization.** Maximize `wᵀ·Cov·w` subject to
`wᵀw = 1` (unit length — otherwise variance is trivially maximized by scaling w to
infinity). Use a Lagrange multiplier λ for the constraint:

```
L(w, λ) = wᵀ Cov w - λ(wᵀw - 1)
```

**Step 2 — take the gradient w.r.t. w and set to zero.** Using the matrix-calculus
identities `∂(wᵀAw)/∂w = 2Aw` (for symmetric A, which Cov always is) and
`∂(wᵀw)/∂w = 2w`:

```
∂L/∂w = 2·Cov·w - 2λw = 0
      → Cov·w = λw
```

**This is exactly the eigenvector equation.** The vector w that makes the gradient
of the Lagrangian vanish must satisfy `Cov·w = λw` — by definition, w is an
eigenvector of Cov with eigenvalue λ. There is no separate "PCA algorithm" distinct
from eigendecomposition; maximizing variance subject to a unit-length constraint
*is*, after two lines of calculus, the eigenvector equation.

**Step 3 — which eigenvalue?** Substitute the constraint back into the objective:
`wᵀ·Cov·w = wᵀ(λw) = λ(wᵀw) = λ·1 = λ`. So the variance captured by direction w
equals exactly its eigenvalue λ. To MAXIMIZE variance, pick the eigenvector with the
LARGEST eigenvalue — that's PC1. The second-largest eigenvalue's eigenvector
(subject to being orthogonal to PC1, a constraint added for subsequent components)
is PC2, and so on. This is why `explained_variance_ratio_ = λᵢ/Σλⱼ` — each
component literally captures exactly λᵢ units of variance, verified algebraically
here, not just empirically.

### Degenerate Case — More Features Than Samples (Singular Covariance Matrix)

PCA on a dataset with n=3 samples and k=5 features (common in genomics: few
patients, many genes measured) breaks the naive eigendecomposition approach.

```
X (3 samples, 5 features, already centered):
  [[ 1,  2, -1,  0,  3],
   [-1, -2,  1,  0, -3],
   [ 0,  0,  0,  0,  0]]

Cov = (1/2) XᵀX  is a 5×5 matrix, but X only has rank ≤ min(3,5) = 3
    (in fact here rank(X) = 1, since row 2 = -row 1 and row 3 = 0 — all rows are
    scalar multiples of a single direction)
```

A 5×5 covariance matrix built from data of rank ≤ 3 can have AT MOST 3 nonzero
eigenvalues — the other 2 (or more) are *exactly* zero, meaning at least 2
directions in the original 5-dimensional feature space have precisely zero
variance across these 3 samples. This isn't a numerical-precision near-zero like
the multicollinearity example in Lesson 06 — it's an exact, structural
consequence of `rank(XᵀX) = rank(X) ≤ min(n,k)`: **with n samples, you can never
have more than n-1 (centered data loses one degree of freedom) meaningfully
nonzero principal components, no matter how many features k you started with.**
A naive implementation requesting `PCA(n_components=5)` on this data will not
crash, but will report 2+ components with `explained_variance_ratio_` of exactly
(or numerically indistinguishable from) 0.0 — attempting to use those components
for anything downstream is fitting to floating-point noise, not real structure.
This is the mechanism behind the common genomics/bioinformatics warning "you can't
extract more principal components than you have samples" — it's not a software
limitation, it's a rank constraint from linear algebra.

```python
import numpy as np
X_centered = np.array([[-2,-2], [-1,-1], [1,1], [2,2]])
cov = np.cov(X_centered.T)                      # matches the hand-computed [[3.33,3.33],[3.33,3.33]]
eigvals, eigvecs = np.linalg.eig(cov)
print("eigenvalues:", eigvals)                   # [6.667, 0.0] (order may vary)
print("eigenvectors:\n", eigvecs)                # columns ≈ [0.707, 0.707] and [-0.707, 0.707]
```

### Using PCA

```python
from sklearn.decomposition import PCA
from sklearn.datasets import load_digits
import matplotlib.pyplot as plt

# Load handwritten digits (64 features = 8×8 pixels)
X, y = load_digits(return_X_y=True)
print(X.shape)   # (1797, 64)

# Reduce to 2D for visualization
pca_2d = PCA(n_components=2)
X_2d = pca_2d.fit_transform(X)

plt.figure(figsize=(10, 8))
scatter = plt.scatter(X_2d[:, 0], X_2d[:, 1], c=y, cmap='tab10', alpha=0.6)
plt.colorbar(scatter)
plt.title("Digits dataset — PCA to 2D")
# Even in 2D, different digit classes separate visibly!
```

### How Much Variance to Keep

```python
# Choose number of components to retain 95% of variance
pca_95 = PCA(n_components=0.95)   # automatically selects n to keep 95%
X_compressed = pca_95.fit_transform(X)
print(f"Original dimensions: {X.shape[1]}")          # 64
print(f"Compressed dimensions: {X_compressed.shape[1]}")  # ~29
print(f"Variance retained: {pca_95.explained_variance_ratio_.sum():.4f}")

# Plot cumulative explained variance
pca_full = PCA()
pca_full.fit(X)
cumvar = np.cumsum(pca_full.explained_variance_ratio_)
plt.plot(cumvar)
plt.axhline(0.95, color='r', linestyle='--', label='95%')
plt.xlabel("Number of components")
plt.ylabel("Cumulative explained variance")
```

---

## t-SNE and UMAP — Nonlinear Dimensionality Reduction

PCA is linear — it can't capture curved structures in high-dimensional data.
t-SNE and UMAP are nonlinear and better for visualization.

```
PCA  → Linear projection. Fast. Good for preprocessing. Reproducible.
t-SNE → Nonlinear. Great for visualization. Slow on large data. NOT for preprocessing.
UMAP  → Nonlinear. Faster than t-SNE. Preserves global structure better. Can preprocess.
```

```python
from sklearn.manifold import TSNE
import umap  # pip install umap-learn

# t-SNE — great for visualizing high-dimensional embeddings
tsne = TSNE(n_components=2, perplexity=30, random_state=42)
X_tsne = tsne.fit_transform(X)   # slow on large datasets

# UMAP — faster, often better structure preservation
reducer = umap.UMAP(n_components=2, random_state=42)
X_umap = reducer.fit_transform(X)
```

**Critical warning about t-SNE:**
- Distances between clusters in t-SNE plot are NOT meaningful
- Only cluster membership (which points are together) is meaningful
- Never use t-SNE for dimensionality reduction before training — only for visualization

---

## Anomaly Detection — Isolation Forest

Find unusual points without labeled anomalies:

```python
from sklearn.ensemble import IsolationForest

# Isolation Forest: anomalies are "isolated" with fewer splits
iso = IsolationForest(contamination=0.05, random_state=42)
labels = iso.fit_predict(X_scaled)
# -1 = anomaly, 1 = normal

anomaly_mask = labels == -1
print(f"Anomalies detected: {anomaly_mask.sum()}")
```

---

## Failure Modes & Production War Stories

**1. K-Means customer segmentation produced one cluster of 4,970 customers and
three clusters of fewer than 10 each, out of 5,000 total — a scale problem, not an
algorithm bug.** The feature set included `customer_id_numeric` (a 6-digit ID,
range 100,000-999,999) alongside `monthly_spend` (range $10-$500). Because K-Means
uses raw Euclidean distance, the ID feature's variance (on the order of 10^10)
completely dominated the distance calculation over spend's variance (on the order
of 10^4) — clusters were effectively formed by ID ranges, an artifact with zero
business meaning. Diagnosed by computing per-feature variance post-scaling
expectation vs actual (`X.var(axis=0)` before scaling showed the ID column's
variance at 6+ orders of magnitude larger than any other feature). Fix: drop
non-meaningful ID-like columns entirely before clustering (never just "scale
everything" — an ID has no meaningful magnitude to preserve even after scaling)
and always inspect `StandardScaler` output ranges before fitting K-Means.

**2. Elbow method showed no clear elbow (a smooth, gradually decreasing curve from
K=2 to K=15) on a real customer dataset, and the team spent two days debating
K=4 vs K=7 vs K=9 before realizing the underlying data had no natural cluster
structure at all.** Root cause: WCSS decreases monotonically with K by
construction (more clusters can only reduce or maintain total within-cluster
distance — this follows from the same "more partitions can't increase the
minimum" logic as the convergence proof above) — a smooth, elbow-free curve is
itself diagnostic information, suggesting the data is more continuous/gradient-like
than discretely clustered (e.g. customers varying smoothly along a spend spectrum
rather than falling into discrete tiers). Diagnosed by cross-checking with
silhouette score across the same K range — silhouette scores were uniformly low
(0.15-0.22, versus a typical "good cluster" threshold of 0.5+) at every K, confirming
weak cluster structure rather than a specific "right" K being hard to spot. Fix:
reframed the business problem from "segment customers" to "rank customers along a
continuous score" (e.g. an RFM score), which matched the data's actual structure
better than forcing discrete clusters.

**3. PCA fit on training data reduced 200 features to 15 components capturing 95%
variance, but applying the SAME `PCA` object to a new data batch six months later
silently produced garbage downstream predictions.** Root cause: the production
pipeline accidentally refit a NEW `PCA()` on each new batch instead of reusing the
`.transform()` of the object fit once on training data — because eigenvectors are
sign-ambiguous and can reorder if eigenvalues are close, "PC3" in the new batch's
independently-fit PCA could be a completely different direction (or the same
direction with flipped sign) than "PC3" in the original — feeding that into a
model trained on the original PC ordering silently corrupted every prediction
without throwing any error. Diagnosed by comparing the components_ matrix
(`np.allclose(pca_old.components_, pca_new.components_)`) between two "supposedly
identical" fits — they differed substantially. Fix: persist the fitted PCA object
(pickle/joblib) alongside the model and always call `.transform()`, never
`.fit_transform()`, on new data at inference time — exactly analogous to the
StandardScaler fit/transform discipline in Lesson 06.

**4. DBSCAN found "23 clusters" on a dataset the team expected to have 4-5 natural
segments, all because `eps` was tuned on normalized data with a different scale
than production.** `eps=0.5` was chosen via a k-distance plot on a training sample
scaled with a `StandardScaler` fit on that sample; in production, a `MinMaxScaler`
was substituted by mistake in a later pipeline refactor, changing the effective
distance scale of every feature. Since DBSCAN's density threshold (`eps`) is an
absolute distance cutoff, not a relative one, the same `eps=0.5` value that
correctly captured "dense neighborhoods" under standardized features became far
too tight under min-max-scaled features (which compress most points into
[0,1] ranges with different spacing), fragmenting what should have been single
clusters into dozens of tiny ones. Diagnosed by rerunning the k-distance plot
(sorted distances to the 5th nearest neighbor) on the actual production-scaled
data — the "knee" in that plot had moved substantially from the value used to set
eps. Fix: always regenerate the eps-selection k-distance plot on the EXACT
preprocessing pipeline used in production, not a different scaler fit separately.

**5. t-SNE plots were used to justify a business decision ("these two customer
groups are clearly far apart, so target them with different campaigns") based on
the visual distance between two clusters in the 2D t-SNE embedding — a
misinterpretation of what the algorithm guarantees.** t-SNE optimizes to preserve
*local* neighborhood structure (which points are close to which), not global
inter-cluster distances — two clusters that appear far apart in a t-SNE plot could
have any true relationship in the original space (very far, moderately far, or
even overlapping) because t-SNE's cost function has no term constraining absolute
or relative distances between separated clusters, only within-neighborhood
preservation. Diagnosed when a follow-up analysis using actual Euclidean distances
in the original (or PCA-reduced) space showed the two "visually far" t-SNE
clusters were in fact only moderately separated, comparable to within-cluster
spread — the visual gap was an artifact of t-SNE's optimization, not a real
signal. Fix: never make quantitative claims from t-SNE inter-cluster distances;
use it only to sanity-check "are there separable groups at all," and confirm any
specific distance claim using the original feature space or PCA.

---

## Interview-Level Drills

**Q1. Derive, using the Lagrangian argument above, why the SECOND principal
component must be constrained to be orthogonal to the first — what breaks if you
don't add that constraint?**

**Answer:** Without an orthogonality constraint, maximizing `wᵀCov·w` subject only
to `‖w‖=1` has PC1's direction (the global maximizer) as its unconstrained
solution EVERY time — solving the same optimization problem twice with no
additional constraint just returns the same eigenvector again. To find a genuinely
different, complementary direction, you must explicitly add `w₂ᵀw₁=0` as a second
constraint, turning the Lagrangian into
`L = w₂ᵀCov w₂ - λ(w₂ᵀw₂-1) - μ(w₂ᵀw₁)`; taking the gradient and using the fact
that `Cov·w₁ = λ₁w₁` (from the first-order condition on w₁) shows the μ term
vanishes at the solution, reducing back to `Cov·w₂ = λ₂w₂` — i.e. the SECOND
eigenvector, which is automatically orthogonal to the first because the covariance
matrix is symmetric (spectral theorem: eigenvectors of a symmetric matrix
corresponding to distinct eigenvalues are always orthogonal). So the orthogonality
constraint isn't an extra assumption bolted on; it's what guarantees you find a
NEW direction rather than rediscovering PC1, and it's automatically satisfied by
the eigendecomposition structure once imposed.

**Q2. A colleague standardizes features, runs PCA, and keeps only the top 2
components with 40% combined explained variance, then trains a classifier on those
2 components and gets much worse performance than using all original features.
What's the mechanism, and is dropping to 2 components ever still justified?**

**Answer:** PCA selects directions of maximum VARIANCE, which is not the same as
directions of maximum CLASS SEPARABILITY (that's what LDA does instead) — a
direction with lots of variance can be completely uninformative about the label
(e.g. random measurement noise that happens to have large spread), while a
direction with modest variance could perfectly separate the classes. At only 40%
combined variance retained, you're very likely discarding label-relevant
information that lived in components 3 through k. Dropping to 2 components is
still justified when the goal is visualization/exploration (accepting information
loss for human interpretability) or when the original feature count is so large
relative to sample size that variance (even if imperfectly aligned with the label)
substantially reduces overfitting — but for a performance-critical classifier with
adequate sample size, this is a case of the wrong dimensionality-reduction tool for
the job.

**Q3. What's the first thing you'd check if K-Means silhouette score is negative
(below 0) for a nontrivial fraction of points?**

**Answer:** A negative silhouette for a point means it's on average CLOSER to
points in a different cluster than to points in its own assigned cluster — this
usually indicates either (a) K is set too high, forcing the algorithm to split a
single natural cluster into two adjacent pieces, where points near the split
boundary end up closer to the "wrong" adjacent cluster's centroid than their own,
or (b) the clusters are genuinely non-convex/non-spherical, which K-Means
structurally cannot represent well (per its Euclidean, spherical-cluster
assumption) even at the "right" K. First diagnostic: rerun the elbow/silhouette
sweep across a WIDER range of K, including lower values, to check if fewer, larger
clusters reduce the negative-silhouette fraction — if so, K was simply too high.
If negative silhouettes persist even at low K, switch diagnostic tools entirely:
visualize with PCA or plot pairwise feature scatterplots looking for elongated,
curved, or ring-shaped structure, and consider DBSCAN or spectral
clustering instead of forcing K-Means's spherical assumption onto non-spherical data.

**Q4. Why can PCA never produce more non-trivial components than `min(n_samples-1,
n_features)`, and what specifically breaks if a naive implementation ignores this?**

**Answer:** Derived above via `rank(Cov) = rank(XᵀX) = rank(X) ≤ min(n,k)`, and
centering the data (subtracting the mean) removes exactly one further degree of
freedom (the centered rows always sum to the zero vector, a single linear
constraint), so the maximum useful rank is `min(n-1, k)`. Beyond that many
components, eigenvalues are exactly zero (not just small), so their
"eigenvectors" are undefined up to an arbitrary choice within the zero-eigenvalue
subspace — a naive implementation that proceeds to normalize and report these
directions as if they were meaningful principal components is reporting numerical
noise/arbitrary basis vectors as if they were signal, which can silently corrupt
any downstream distance calculation, reconstruction, or interpretation that treats
all reported components as equally valid.

**Q5. You need to cluster 50 million rows using K-Means. Standard K-Means requires
computing distances from every point to every centroid at every iteration. What's
the actual compute bottleneck, and how does Mini-Batch K-Means address it?**

**Answer:** Standard (Lloyd's) K-Means recomputes assignments for ALL n points
against all K centroids every iteration — cost per iteration is `O(n·K·d)` for d
dimensions; with n=50M this becomes the dominant cost, and importantly it must be
repeated for potentially dozens of iterations until convergence, and again across
`n_init` restarts. Mini-Batch K-Means addresses this the same way mini-batch
gradient descent addresses the analogous problem in Lesson 05: instead of using
ALL n points to update centroids each iteration, it draws a small random batch
(e.g. 1,000 points), assigns just that batch, and updates centroids with a
running/weighted average incorporating the new batch's contribution — reducing
per-iteration cost to `O(batch_size·K·d)`, independent of n. The trade-off,
exactly analogous to SGD vs batch GD, is noisier (higher-variance) centroid
updates per step, requiring more total iterations to reach a comparably converged
solution, but each iteration is so much cheaper that the net wall-clock time is
typically far lower for very large n.

---

## Summary

- K-Means: partitions into K spherical clusters by repeatedly assigning-then-averaging;
  the mean update is the exact calculus-derived minimizer of WCSS for a fixed
  assignment, and the two-step loop provably converges (monotonically non-increasing,
  bounded below) to a LOCAL optimum — hence `n_init=10+` to hedge against bad optima
  and degenerate (empty-cluster) initializations. Choose K with Elbow + Silhouette.
- DBSCAN: density-based, finds arbitrary shapes, identifies outliers, no K needed —
  but its `eps` is an absolute distance threshold, sensitive to the exact scaler used.
- PCA: derived via Lagrange multipliers from "maximize variance subject to unit
  length," which reduces exactly to the eigenvector equation `Cov·w=λw` — not an
  assertion, a two-line derivation. Bounded to at most `min(n-1, k)` non-trivial
  components — you cannot extract more signal directions than you have independent
  samples.
- t-SNE/UMAP: nonlinear visualization; t-SNE preserves only local neighborhood
  structure, never inter-cluster distances — don't draw quantitative conclusions
  from how far apart clusters look in a t-SNE plot.
- Always standardize features before clustering or PCA, and always persist/reuse a
  fitted transformer rather than refitting on new data at inference time.

---

## Check Your Understanding — Q&A

### Q1. K-Means gives different results each run. Why? How do you fix it?

**Answer:** K-Means is sensitive to initial centroid placement — different random starts
lead to different local optima. Fix: use `n_init=10` (or higher) to run the algorithm
10 times with different random initializations and keep the best result (lowest inertia).
Also use `random_state` for reproducibility of a specific run.

---

### Q2. When would you use DBSCAN instead of K-Means?

**Answer:** When you don't know K in advance, when clusters are non-spherical (elongated,
curved, irregular shapes), when you expect outliers that should be identified rather than
forced into clusters, or when cluster density varies. K-Means forces every point into a
cluster and assumes spherical shape — DBSCAN handles arbitrary shapes and labels sparse
points as noise.

---

### Q3. After PCA, can you recover the original features?

**Answer:** Yes, approximately. PCA is invertible: `X_recovered = pca.inverse_transform(X_compressed)`.
But if you kept fewer components than original features, the reconstruction is approximate —
you lost the variance in the dropped components. The more variance you kept (e.g., 95%),
the more accurate the reconstruction. This is used in image compression and denoising.

---

### Q4. You have 10,000 features and want to train an XGBoost model. Should you use PCA first?

**Answer:** Usually no for tree models — trees handle high-dimensional data well and PCA
destroys interpretability of the features. PCA is more useful for distance-based methods
(KNN, SVM with RBF kernel) and neural networks where many features slow training.
For tree models, use feature importance to drop irrelevant features instead.
For linear models with many correlated features, PCA can help by removing multicollinearity.

---

## Hands-On Practice Tasks

### Task 1 — K-Means Customer Segmentation

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# Simulate customer data
np.random.seed(42)
n = 500
data = pd.DataFrame({
    'monthly_spend':     np.concatenate([
        np.random.normal(50, 15, 150),     # low spenders
        np.random.normal(200, 30, 200),    # medium spenders
        np.random.normal(500, 60, 150)     # high spenders
    ]),
    'visit_frequency':   np.concatenate([
        np.random.normal(2, 0.5, 150),
        np.random.normal(8, 1.5, 200),
        np.random.normal(15, 2, 150)
    ]),
    'product_variety':   np.concatenate([
        np.random.normal(3, 1, 150),
        np.random.normal(7, 2, 200),
        np.random.normal(12, 2, 150)
    ])
})
data = data.clip(lower=0)   # no negatives

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(data)

# Find optimal K
inertias, silhouettes = [], []
K_range = range(2, 9)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X_scaled, labels))
    print(f"K={k}: inertia={km.inertia_:.0f}, silhouette={silhouettes[-1]:.3f}")

# Best K = 3 (highest silhouette)
best_k = K_range[np.argmax(silhouettes)]
print(f"\nBest K = {best_k}")

# Fit and label segments
km_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
data['segment'] = km_final.fit_predict(X_scaled)

# Profile each segment
print("\nSegment profiles:")
print(data.groupby('segment').mean().round(1))

# Assign business labels
segment_labels = {0: 'Low-Value', 1: 'Mid-Value', 2: 'High-Value'}
data['segment_name'] = data['segment'].map(segment_labels)
print(f"\nSegment sizes:\n{data['segment_name'].value_counts()}")
```

---

### Task 2 — PCA for Visualization and Preprocessing

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

# Load digits: 8×8 pixel images = 64 features
X, y = load_digits(return_X_y=True)
print(f"Original shape: {X.shape}")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# How many components to keep?
pca_full = PCA()
pca_full.fit(X_scaled)
cumvar = np.cumsum(pca_full.explained_variance_ratio_)

plt.figure(figsize=(12, 4))
plt.subplot(1, 3, 1)
plt.plot(range(1, len(cumvar)+1), cumvar * 100)
plt.axhline(95, color='r', linestyle='--', label='95%')
plt.axhline(99, color='g', linestyle='--', label='99%')
plt.xlabel('Components'); plt.ylabel('Cumulative variance %')
plt.title('How many PCA components needed?')
plt.legend()

# Components needed for 95% and 99%
print(f"Components for 95% variance: {np.argmax(cumvar >= 0.95) + 1}")
print(f"Components for 99% variance: {np.argmax(cumvar >= 0.99) + 1}")

# 2D visualization
pca_2d = PCA(n_components=2)
X_2d = pca_2d.fit_transform(X_scaled)
plt.subplot(1, 3, 2)
scatter = plt.scatter(X_2d[:, 0], X_2d[:, 1], c=y, cmap='tab10', alpha=0.6, s=10)
plt.colorbar(scatter)
plt.title('Digits in 2D PCA space')

# Compare classification: all features vs PCA-compressed
scores_full = cross_val_score(LogisticRegression(max_iter=1000), X_scaled, y, cv=5)
for n_comp in [10, 20, 30, 50]:
    pca = PCA(n_components=n_comp)
    X_pca = pca.fit_transform(X_scaled)
    scores = cross_val_score(LogisticRegression(max_iter=1000), X_pca, y, cv=5)
    print(f"PCA({n_comp:2d} components): {scores.mean():.4f} vs full {scores_full.mean():.4f}")

plt.tight_layout()
plt.savefig('pca_digits.png', dpi=100, bbox_inches='tight')
```

---

## What Top 1% Engineers Know

**1. The number K in K-Means is your biggest decision — don't guess.**
Always use both Elbow AND Silhouette. When they agree, you're confident. When they disagree,
visualize the clusters in 2D (PCA) and check if they make business sense. "The right K"
is often a business question: does 3 customer segments give actionable insights vs 5?

**2. Clustering is unsupervised but evaluation can still be done.**
Use Silhouette Score and Davies-Bouldin Index. After clustering, validate with a labeled sample:
do domain experts agree that samples in the same cluster are actually similar? If not,
reconsider your features, distance metric, or algorithm.
