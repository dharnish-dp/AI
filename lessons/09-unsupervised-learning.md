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

## Summary

- K-Means: partitions into K spherical clusters by repeatedly assigning-then-averaging. Choose K with Elbow + Silhouette.
- DBSCAN: density-based, finds arbitrary shapes, identifies outliers, no K needed.
- PCA: literally the eigenvectors of the covariance matrix, ranked by eigenvalue (variance). Use for preprocessing + visualization.
- t-SNE/UMAP: nonlinear visualization. t-SNE is slow; UMAP is faster and preserves structure.
- Always standardize features before clustering or PCA.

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
