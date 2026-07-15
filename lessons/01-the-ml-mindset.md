# Lesson 01 — The ML Mindset: How Machines Learn

## Goal
Understand *what machine learning actually is*, how it differs from normal programming,
and build the mental model you'll use for every algorithm in this course.

## Prerequisites
None — this is the starting point.

## After This Lesson You Will Be Able To
- Explain the fundamental difference between programming and machine learning
- Describe the three types of machine learning and when to use each
- Define what a "model", "training", and "inference" mean precisely
- Identify whether a problem needs ML or just normal code

---

## The Problem Normal Code Can't Solve

As a Python engineer, you think in rules:

```python
def is_spam(email):
    if "FREE MONEY" in email.subject:
        return True
    if "click here" in email.body.lower():
        return True
    return False
```

This works for the cases you thought of. But spam evolves. New spam you've never
seen will get through. The rules you write are only as good as the examples you
manually thought of.

**The spam problem has an infinite number of rules.** No human can write them all.

---

## How the Next Three Lessons Connect to This One

Before you touch any math, know exactly why you're learning it. Every "abstract" math
concept in Lessons 02–04 maps directly onto something you just read above:

```
"Data + Output → Rules"           needs a way to REPRESENT data numerically
                                   → Lesson 02 (Linear Algebra): every house, email,
                                     or image becomes a VECTOR of numbers.

"Adjust parameters slightly       needs a way to know WHICH DIRECTION to adjust
 to be less wrong"                 → Lesson 03 (Calculus): the GRADIENT tells you
                                     exactly that — for every single parameter.

"Measure how wrong it was         needs a principled definition of "wrong"
 (this is loss)"                   → Lesson 04 (Probability): loss functions like
                                     MSE and cross-entropy come directly from
                                     probability theory, not guesswork.
```

So when Lesson 02 spends pages on dot products, remember: a model's prediction
*is* a dot product. When Lesson 03 spends pages on derivatives, remember: training
*is* gradient descent. The math isn't a prerequisite hoop to jump through — it's a
literal description of what's happening inside `model.fit()`.

---

## The ML Insight

What if instead of you writing the rules, you showed the computer thousands of
examples and let it *discover the rules itself*?

```
NORMAL PROGRAMMING:
  Rules + Data → Output
  You write: "If X then Y"

MACHINE LEARNING:
  Data + Output → Rules
  You show: "Here are X's that map to Y's — figure out the pattern"
```

This is the entire insight behind machine learning.

**Machine learning is pattern extraction from data.**
You don't tell the computer the rules. You give it labeled examples
and it figures out the rules that best explain those examples.

---

## A Concrete Example

### Normal Programming (Brittle)
```python
def predict_house_price(bedrooms, sqft):
    price = bedrooms * 50000 + sqft * 200
    return price
```
You guessed these weights. They're probably wrong for your city, your decade, your market.

### Machine Learning (Learned from Data)
```
You give the model:
  [3 bed, 1200 sqft] → $320,000
  [4 bed, 1800 sqft] → $480,000
  [2 bed, 900 sqft]  → $210,000
  ... 50,000 more examples

The model finds: price ≈ 45,213 × bedrooms + 187.4 × sqft + 12,000
              (learned from the actual data, not guessed by you)
```

The model learned that bedrooms are worth $45k and sqft is worth $187 **in this specific market**.
You couldn't have guessed that. The data told it.

---

## The Three Types of ML

### 1. Supervised Learning
You give the model labeled examples: inputs + correct answers.
The model learns to map inputs → outputs.

```
Examples (labeled):
  Photo of cat → "cat"
  Photo of dog → "dog"
  Email text → "spam" / "not spam"
  House features → $350,000

What it produces: A function that predicts the label for new inputs
Use when: You have labeled data and want to predict something
```

**Most common type.** 80% of real-world ML is supervised learning.

---

### 2. Unsupervised Learning
You give the model unlabeled data.
The model finds hidden structure — patterns, groups, compression.

```
Examples (no labels):
  10,000 customer purchase histories (no labels)

What it finds: "Customers cluster into 4 groups:
               Group 1: buys fitness equipment on weekends
               Group 2: buys books and coffee
               Group 3: bulk grocery buyers
               Group 4: gadget enthusiasts"

Use when: You want to find structure in data, not predict a specific output
```

---

### 3. Reinforcement Learning
An agent learns by taking actions in an environment and receiving rewards/penalties.
No labeled data — the model learns from trial and error.

```
Environment: Chess board
Agent: AI player
Actions: Move pieces
Reward: Win = +1, Lose = -1

The agent tries millions of games, learns which moves lead to wins.
Result: AlphaZero, which beats all human grandmasters.

Use when: Sequential decision-making, games, robotics
```

**For this course, we focus primarily on supervised + unsupervised.
Reinforcement learning is its own specialty.**

---

## The Three Core Concepts

### Model
A function that takes inputs and produces a prediction.

```
model(house_features) → predicted_price
model(email_text)     → spam_probability
model(image_pixels)   → "cat" or "dog"
```

A model is NOT magic. It's math. Specifically: a function with learned parameters.

---

### Training
The process of adjusting a model's parameters until it makes good predictions.

```
BEFORE TRAINING:
  model(house) → random garbage prediction
                 (parameters are initialized randomly)

DURING TRAINING (repeated many times):
  1. model makes a prediction
  2. compare prediction to correct answer
  3. measure how wrong it was (this is "loss")
  4. adjust parameters slightly to be less wrong
  5. repeat with next example

AFTER TRAINING:
  model(house) → accurate prediction
                 (parameters learned from data)
```

Training = parameter optimization. Nothing mystical.

---

### Inference
Using a trained model to make predictions on new data.

```
Training:  slow, expensive, happens once (or occasionally)
           Millions of examples → adjusted parameters

Inference: fast, cheap, happens constantly
           New input → prediction (uses the learned parameters)
```

When you use ChatGPT, you're doing inference. The training happened months
before, on thousands of GPUs. Inference uses the result.

---

## What ML Is NOT Good At

ML is not the answer to every problem. Use it when:

| Use ML when... | Don't use ML when... |
|---|---|
| Rules are too complex to write manually | Rules are simple and known |
| Data is available in large quantities | Data is scarce |
| Patterns exist but aren't obvious | Problem is deterministic |
| Input is unstructured (text, images) | A lookup table would work |
| Performance improves with more data | You need 100% correctness |

```python
# DON'T use ML for this:
def celsius_to_fahrenheit(c):
    return c * 9/5 + 32     # exact formula exists, ML would be absurd

# DO use ML for this:
# detect_cancer_in_xray(image) → True/False
# Rules are impossibly complex. Only patterns from thousands of scans work.
```

---

## The ML Workflow (Used for Every Project)

```
1. PROBLEM DEFINITION
   What are you predicting? What does success look like?

2. DATA COLLECTION
   Gather labeled examples. More is (usually) better.

3. EXPLORATORY DATA ANALYSIS (EDA)
   Understand what your data looks like. Find patterns, outliers, missing values.

4. FEATURE ENGINEERING
   Transform raw data into the numerical form the model can use.

5. MODEL SELECTION
   Choose an algorithm appropriate for your data and problem type.

6. TRAINING
   Fit the model on your training data.

7. EVALUATION
   Measure how well it performs on data it has NEVER seen.

8. ITERATION
   Go back to step 2, 4, or 5 based on what you found.

9. DEPLOYMENT
   Put the model in production where it can make real predictions.

10. MONITORING
    Watch for degradation as the real world changes.
```

This workflow applies whether you're building a spam filter or a self-driving car.

---

## The Vocabulary You'll Use Every Day

| Term | Precise Meaning |
|------|----------------|
| **Feature** | An input variable (column) the model uses to predict |
| **Label / Target** | The output we're trying to predict |
| **Sample / Instance** | One row of data — one example |
| **Dataset** | Collection of all samples |
| **Training set** | Data used to train the model |
| **Test set** | Data the model never saw — used to evaluate real performance |
| **Parameters** | The numbers inside the model adjusted during training (also called "weights") |
| **Hyperparameters** | Settings you choose before training (not learned from data) |
| **Loss / Cost** | A number measuring how wrong the model's predictions are |
| **Overfitting** | Model memorized training data, fails on new data |
| **Underfitting** | Model is too simple, misses the pattern even in training data |
| **Epoch** | One full pass through the entire training dataset |
| **Batch** | A small subset of training data processed at once |

---

## Summary

- ML = letting data find the rules, instead of you writing rules manually
- Three types: Supervised (predict labels), Unsupervised (find structure), Reinforcement (learn from rewards)
- Core concepts: Model (the function), Training (adjusting parameters), Inference (using the result)
- ML workflow: Problem → Data → EDA → Features → Model → Train → Evaluate → Deploy → Monitor
- Don't use ML when a simple rule or formula works

---

## Check Your Understanding — Q&A

### Q1. What is the fundamental difference between normal programming and machine learning?

**Answer:** In normal programming, you write rules (if X then Y) and apply them to data
to produce output. In machine learning, you provide data + outputs and the algorithm
*extracts the rules itself*. ML inverts the process — instead of Rules + Data → Output,
it's Data + Output → Rules.

**Common mistake:** Saying ML is "smarter" programming. No — it's a different paradigm.
The model has no understanding. It finds statistical patterns that map inputs to outputs.

---

### Q2. You want to detect fraudulent credit card transactions. Is this supervised or unsupervised? Why?

**Answer:** Supervised. You have labeled historical data: transactions marked "fraud" or
"legitimate" by human reviewers. You train a model to predict that label for new transactions.

If you had NO labels — just transaction patterns — you could use unsupervised learning to
find unusual clusters. But if you have labeled fraud examples, supervised is better and
more accurate.

---

### Q3. What is the difference between a parameter and a hyperparameter?

**Answer:** Parameters are the values *inside* the model that get updated during training —
the weights and biases. The training process adjusts them automatically.

Hyperparameters are settings you choose *before* training — things like learning rate,
number of layers, or how many trees in a forest. They control the training process itself
but are not learned from data.

---

### Q4. A model gets 99% accuracy on training data but 60% accuracy on test data. What happened?

**Answer:** Overfitting. The model memorized the training examples instead of learning
the general pattern. It learned the noise in the training data, which doesn't exist in
new examples. The gap between training performance and test performance is the diagnostic
sign of overfitting.

---

## Hands-On Practice Tasks

Do these NOW. Reading is not enough — top 1% engineers have muscle memory from building.

Skill: [Sklearning](/skills/sklearning.md)

### Task 1 — Your First ML Model in 15 Lines (Run This Right Now)

```python
# pip install scikit-learn pandas numpy
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import numpy as np

# Generate synthetic classification data
X, y = make_classification(n_samples=1000, n_features=10, n_informative=5,
                            n_classes=2, random_state=42)

# Split: 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train
model = LogisticRegression(random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred))

# CHALLENGE: Change n_informative from 5 to 1 and re-run.
# What happens to accuracy? Why?
```

**Expected output:** ~85-90% accuracy. Understand every line before moving on.

---

### Task 2 — Break It on Purpose (Learn from Failure)

```python
# Run this and observe what happens:
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=200, n_features=20, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# NO depth limit — watch it overfit
tree_overfit = DecisionTreeClassifier()
tree_overfit.fit(X_train, y_train)
print(f"OVERFIT  — Train: {tree_overfit.score(X_train, y_train):.4f}  Test: {tree_overfit.score(X_test, y_test):.4f}")

# WITH depth limit — compare
tree_good = DecisionTreeClassifier(max_depth=4)
tree_good.fit(X_train, y_train)
print(f"GOOD FIT — Train: {tree_good.score(X_train, y_train):.4f}  Test: {tree_good.score(X_test, y_test):.4f}")

# CHALLENGE: Try max_depth=1, 2, 3, 4, 5, 10, None
# Plot train score and test score vs max_depth.
# Where is the crossover? What does the graph teach you about the bias-variance tradeoff?
```

---

### Task 3 — The Three Types in Action

```python
# Run all three types of learning to see the difference

# 1. SUPERVISED — predict labels from features
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
X, y = load_iris(return_X_y=True)
model = RandomForestClassifier(n_estimators=50, random_state=42)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2)
model.fit(X_tr, y_tr)
print(f"Supervised accuracy: {model.score(X_te, y_te):.4f}")

# 2. UNSUPERVISED — find clusters without labels
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
kmeans.fit(X_scaled)
# Compare cluster labels to true labels (should roughly match for Iris)
from sklearn.metrics import adjusted_rand_score
print(f"Clustering ARI: {adjusted_rand_score(y, kmeans.labels_):.4f}")
# ARI close to 1.0 = clusters match classes well

# 3. DIMENSIONALITY REDUCTION — compress for visualization
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
pca = PCA(n_components=2)
X_2d = pca.fit_transform(X_scaled)
plt.scatter(X_2d[:, 0], X_2d[:, 1], c=y, cmap='Set1', alpha=0.7)
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
plt.title('Iris Dataset — PCA to 2D')
plt.savefig('iris_pca.png', dpi=100, bbox_inches='tight')
print(f"Variance explained: {pca.explained_variance_ratio_.sum():.1%}")
```

---

### Task 4 — Decide: ML or No ML?

For each problem below, decide: rule-based code, classical ML, or deep learning?
Write your reasoning, then check the answers.

```
Problem 1: Convert Celsius to Fahrenheit
Problem 2: Detect whether an email is spam
Problem 3: Predict tomorrow's stock price
Problem 4: Recognize a face in a photo
Problem 5: Sort a list of numbers
Problem 6: Recommend movies to a user based on their watch history
Problem 7: Compute 15% tip on a restaurant bill
Problem 8: Detect anomalies in server logs
```

**Answers:**
1. Rule-based (exact formula: C × 9/5 + 32) — ML would be absurd
2. Classical ML (logistic regression or gradient boosting on text features) — ML appropriate
3. Classical ML or deep learning — but beware: financial prediction is very hard, near-random
4. Deep learning (CNN) — rules impossible, labeled data available
5. Rule-based (sort algorithm) — completely deterministic
6. ML (collaborative filtering, neural recommender) — pattern from behavior
7. Rule-based — simple math
8. Classical ML (isolation forest, or statistical thresholds) — no labels needed

---

## What Top 1% Engineers Know (That Others Miss)

**1. ML is not always the answer.**
The best ML engineers know when NOT to use ML. Before proposing a model, ask: "Can I solve
this with a lookup table, a simple formula, or 10 lines of if/else?" If yes — do that.
Models are expensive to build, deploy, and maintain.

**2. The data determines the ceiling.**
No algorithm overcomes fundamentally bad data. If your training data is biased, mislabeled,
or doesn't represent production inputs — your model will fail regardless of which algorithm
you use. Understanding your data is more valuable than knowing 50 algorithms.

**3. Always establish a baseline first.**
Before training any model, answer: "What would a naive predictor get?" For classification:
always predict the majority class. For regression: always predict the mean. If your fancy
model doesn't beat that baseline, something is wrong — usually with your evaluation, not the model.

**4. Evaluation is everything.**
You cannot improve what you don't measure correctly. A model with 99% accuracy on imbalanced
data might be completely useless. Always evaluate on held-out data, always use the right metric
for the task, always ask "what would it take for a bad model to score well on this metric?"

