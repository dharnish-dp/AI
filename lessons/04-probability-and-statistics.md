# Lesson 04 — Probability & Statistics for ML

## Goal
Master the probability and statistics concepts that appear constantly in ML:
distributions, Bayes, maximum likelihood, and why we care about them.

## Prerequisites
Lesson 03 — Calculus and Gradients

## After This Lesson You Will Be Able To
- Explain probability distributions and why the Gaussian is everywhere
- Define conditional probability and Bayes' theorem
- Explain maximum likelihood estimation — the foundation of most ML training
- Understand why cross-entropy is the right loss for classification

---

## Probability — A Quick Foundation

Probability measures uncertainty. P(A) = probability event A occurs.

```
P(A) ∈ [0, 1]
P(A) = 0    → impossible
P(A) = 1    → certain
P(spam)     = 0.03  → 3% of emails are spam

P(A) + P(not A) = 1    → exhaustive
P(A or B) = P(A) + P(B)   if A and B are mutually exclusive
```

### Conditional Probability

P(A | B) = probability of A given that B has already occurred.

```
P(email is spam | contains "FREE MONEY") = 0.92
P(email is spam | from a friend's address) = 0.01
```

### Independence

A and B are independent if knowing B tells you nothing about A:
```
P(A | B) = P(A)

Example: coin flip 1 and coin flip 2 are independent.
P(flip2=heads | flip1=heads) = P(flip2=heads) = 0.5
```

---

## Probability Distributions

A probability distribution describes all possible values of a random variable
and how likely each one is.

### Discrete Distributions

**Bernoulli** — single binary event (0 or 1)
```
P(X=1) = p
P(X=0) = 1-p

Example: is this email spam? p=0.03
```

**Categorical** — multiple discrete outcomes
```
P(class=cat) = 0.7
P(class=dog) = 0.2
P(class=bird) = 0.1
Sum = 1.0

This is what a classification model outputs via softmax.
```

### Continuous Distributions

**Gaussian (Normal) Distribution** — the most important in ML

```
f(x) = (1/√(2πσ²)) × exp(-(x-μ)²/(2σ²))

Parameters:
  μ (mu)     = mean (center of the bell curve)
  σ (sigma)  = standard deviation (width of the bell curve)

          ┌─────────────────────────┐
          │        μ                │
          │        ↓                │
          │    ████████             │
          │  ████████████           │
          │ ██████████████          │
          │████████████████         │
          └─────────────────────────┘
            68% of data within ±1σ
            95% of data within ±2σ
            99.7% within ±3σ
```

**Why the Gaussian is everywhere:**
- Central Limit Theorem: sum of many independent random variables → Gaussian
- Real-world measurements (height, weight, errors) are approximately Gaussian
- Assuming Gaussian errors leads to least-squares loss (mean squared error)

```python
import numpy as np
import matplotlib.pyplot as plt

mu, sigma = 0, 1
data = np.random.normal(mu, sigma, 10000)

# Properties
print(data.mean())   # ≈ 0
print(data.std())    # ≈ 1
print(np.percentile(data, 95))  # ≈ 1.645 (95th percentile)
```

---

## Bayes' Theorem — The Most Useful Formula in ML

Bayes' theorem updates beliefs based on evidence:

```
P(A | B) = P(B | A) × P(A) / P(B)

Terms:
  P(A)     = Prior:    probability of A before seeing evidence
  P(B | A) = Likelihood: probability of seeing B if A is true
  P(A | B) = Posterior: probability of A after seeing evidence B
  P(B)     = Evidence:  total probability of B occurring
```

### Example: Medical Test

```
Test for a rare disease:
  P(disease) = 0.001    (1 in 1000 people have it — prior)
  P(positive | disease) = 0.99   (test is 99% sensitive)
  P(positive | no disease) = 0.01  (1% false positive rate)

You test positive. What's the probability you have the disease?

P(disease | positive) = P(positive | disease) × P(disease) / P(positive)

P(positive) = P(positive|disease)×P(disease) + P(positive|no disease)×P(no disease)
            = 0.99 × 0.001 + 0.01 × 0.999
            = 0.00099 + 0.00999
            = 0.01098

P(disease | positive) = 0.99 × 0.001 / 0.01098 ≈ 0.0902 ≈ 9%

Despite a 99% accurate test and a positive result: only 9% chance you have it.
Why? The disease is so rare that false positives dominate.
```

**This is why base rates matter.** A model with 99% accuracy that always predicts
"not fraud" on 99% legitimate transactions has learned nothing.

---

## Maximum Likelihood Estimation — Why We Minimize Loss

**Maximum likelihood estimation (MLE)** is the foundation of why most ML
losses are defined the way they are.

The question: given data, what parameters best explain it?

```
FORMAL DEFINITION:
θ* = argmax_θ P(data | θ)
   = find parameters θ that make the observed data most probable

EQUIVALENT (take log, because log is monotone):
θ* = argmax_θ log P(data | θ)
   = argmin_θ -log P(data | θ)

Minimizing negative log likelihood = maximizing likelihood.
```

### MLE → Mean Squared Error (For Regression)

Assume each prediction has Gaussian noise: y = f(x; θ) + ε, ε ~ N(0, σ²)

```
P(y | x, θ) = (1/√(2πσ²)) × exp(-(y - f(x;θ))²/(2σ²))

log P = -½log(2πσ²) - (y - f(x;θ))²/(2σ²)

Maximizing log P = minimizing (y - f(x;θ))²
                 = minimizing MEAN SQUARED ERROR
```

**MSE is not arbitrary.** It's the loss you get when you assume Gaussian errors
and apply maximum likelihood.

### MLE → Cross-Entropy (For Classification)

Assume outputs are categorical probabilities (Bernoulli/Categorical distribution):

```
For binary classification:
P(y | x, θ) = p^y × (1-p)^(1-y)    (Bernoulli)

log P = y×log(p) + (1-y)×log(1-p)

Maximizing log P = minimizing -(y×log(p) + (1-y)×log(1-p))
                 = minimizing BINARY CROSS-ENTROPY
```

**Cross-entropy is not arbitrary.** It's the loss you get when you assume
categorical outputs and apply maximum likelihood.

**This is why:** MSE for regression, cross-entropy for classification.
They're not guesses — they're derived from probability theory.

---

## Cross-Entropy — The Classification Loss

```python
import numpy as np

def cross_entropy(y_true, y_pred_prob):
    """
    y_true: 1 if positive class, 0 if negative
    y_pred_prob: model's predicted probability of positive class
    """
    # Clip to avoid log(0)
    y_pred_prob = np.clip(y_pred_prob, 1e-15, 1 - 1e-15)
    return -(y_true * np.log(y_pred_prob) + (1 - y_true) * np.log(1 - y_pred_prob))

# Perfect prediction: y=1, p=0.99 → loss ≈ 0.01 (small)
print(cross_entropy(1, 0.99))   # 0.010

# Wrong prediction: y=1, p=0.01 → loss ≈ 4.6 (large)
print(cross_entropy(1, 0.01))   # 4.605

# Uncertain: y=1, p=0.5 → loss ≈ 0.693
print(cross_entropy(1, 0.5))    # 0.693
```

Cross-entropy **heavily penalizes confident wrong predictions** — exactly what you want.
Saying "90% sure it's spam" when it's not spam is much worse than saying "50% sure".

---

## Softmax — Cross-Entropy for More Than Two Classes

Everything above used binary cross-entropy (spam / not spam). Most real classifiers
predict among many classes (cat / dog / bird / ...), and that requires two pieces:

**Softmax** turns a vector of raw model outputs ("logits") into a valid categorical
probability distribution — every value between 0 and 1, summing to 1.

```python
import numpy as np

def softmax(logits):
    """Convert raw scores into probabilities that sum to 1."""
    exp_logits = np.exp(logits - np.max(logits))   # subtract max for numerical stability
    return exp_logits / exp_logits.sum()

logits = np.array([2.0, 1.0, 0.1])     # raw, unnormalized model output for [cat, dog, bird]
probs = softmax(logits)
print(probs)              # [0.659, 0.242, 0.099] — sums to 1.0
```

**Multi-class cross-entropy** then just measures -log(probability assigned to the
*correct* class):

```python
def categorical_cross_entropy(true_class_index, probs):
    return -np.log(probs[true_class_index])

# True label is "cat" (index 0)
print(categorical_cross_entropy(0, probs))   # -log(0.659) ≈ 0.417 — model was right and fairly confident
```

This is what's actually running inside `nn.CrossEntropyLoss()` in PyTorch and the
final layer of virtually every image/text classifier you'll build. Softmax + argmax
is also how a language model picks its next token: logits over the entire
vocabulary → softmax → a probability distribution over every possible next word.

---

## Entropy and KL Divergence — What Cross-Entropy Is *Really* Measuring

Cross-entropy has a name for a reason: it comes from **information theory**, and
seeing where it comes from makes the loss function feel far less arbitrary.

```
ENTROPY of a distribution P — the average "surprise" of outcomes drawn from P:
  H(P) = -Σ P(x) log P(x)

  A fair coin (P=0.5/0.5) has HIGH entropy — every outcome is equally surprising.
  A coin that's 99% heads has LOW entropy — you're rarely surprised.
```

```
CROSS-ENTROPY between the true distribution P and your model's guess Q:
  H(P, Q) = -Σ P(x) log Q(x)

  This is exactly the loss function you've been computing above, where P is the
  true label (e.g. [1, 0, 0] for "definitely a cat") and Q is your model's
  predicted probabilities.
```

```
KL DIVERGENCE — how much "extra surprise" you pay for using Q instead of the true P:
  KL(P || Q) = H(P, Q) - H(P)

  Since the true labels P are fixed (not learned), H(P) is a constant during
  training. Minimizing cross-entropy H(P, Q) is therefore IDENTICAL to minimizing
  KL(P || Q) — you are literally training your model to make its predicted
  distribution match reality as closely as possible.
```

**Why this matters beyond this lesson:** KL divergence reappears constantly later
in this course — it's the core loss term in variational autoencoders, a key
ingredient in RLHF fine-tuning for LLMs (Lesson 24), and the reason "distillation"
(training a small model to mimic a big one) works at all.

---

## Key Statistical Concepts for ML

### Mean and Variance

```python
data = np.array([2, 4, 4, 4, 5, 5, 7, 9])

mean     = data.mean()          # 5.0
variance = data.var()           # 4.0 = average squared deviation from mean
std      = data.std()           # 2.0 = √variance, in same units as data
```

**Variance** = spread. High variance in features → may need normalization.

### Covariance and Correlation

```python
x = np.array([1, 2, 3, 4, 5])
y = np.array([2, 4, 6, 8, 10])   # perfectly correlated with x

# Covariance: how much two variables vary together
cov = np.cov(x, y)[0, 1]         # 5.0

# Correlation: normalized covariance ∈ [-1, 1]
corr = np.corrcoef(x, y)[0, 1]   # 1.0 (perfect positive correlation)
```

Correlation = +1 → perfect positive linear relationship
Correlation = 0 → no linear relationship
Correlation = -1 → perfect negative linear relationship

High correlation between features = multicollinearity = can cause problems in linear models.

### Standard Normal and Z-scores

```python
# Z-score: how many standard deviations from the mean
z = (x - x.mean()) / x.std()

# After z-scoring: mean=0, std=1
# This is "standardization" — used in feature normalization
```

**Feature standardization is critical for gradient descent.** If features have
very different scales (sqft ≈ 1500, bedrooms ≈ 3), gradients point in elongated
directions, and learning is slow. After standardization, gradients are well-behaved.

**Variance shows up again inside the model, not just the input data.** Two places
you'll meet it later in this course:
- **Weight initialization** (Lesson 12): weights are initialized as random draws
  from a distribution with a carefully chosen variance (e.g. Xavier/He
  initialization) — too high and activations explode through layers, too low and
  they vanish, tying straight back to the vanishing/exploding gradient problem
  from Lesson 03.
- **Batch normalization** (used throughout deep learning): literally computes the
  mean and variance of activations *inside* the network, per batch, and
  re-standardizes them — the same z-score operation you just did on raw features,
  applied between layers to keep training stable.

---

## The Expected Value

E[X] = weighted average of all possible outcomes:

```
E[X] = Σ x × P(X=x)          (discrete)
E[X] = ∫ x × f(x) dx         (continuous)
```

For data: E[X] ≈ sample mean.

ML loss functions are expected values:
```
Training loss = (1/n) Σ loss(yᵢ, ŷᵢ)  ≈ E[loss(y, ŷ)]
```

We minimize the average loss over all training examples — an approximation
of the expected loss over the true data distribution.

---

## Summary

- Probability distributions describe uncertainty over outcomes
- Gaussian distribution is ubiquitous — arises naturally from summing random variables
- Bayes' theorem: P(A|B) = P(B|A)×P(A)/P(B) — base rates matter enormously
- Maximum likelihood: find parameters that make data most probable
- MSE = MLE under Gaussian noise assumption
- Cross-entropy = MLE under categorical distribution assumption
- Softmax turns raw model outputs into a probability distribution for multi-class problems
- Cross-entropy = KL divergence (+ a constant) between the true and predicted distributions — this is *why* it's the right loss, not an arbitrary choice
- Feature standardization = critical preprocessing step for gradient descent; the same variance idea reappears in weight init and batch norm

---

## Check Your Understanding — Q&A

### Q1. Why does a model trained with MSE loss correspond to assuming Gaussian noise?

**Answer:** MLE with a Gaussian likelihood leads to minimizing (y - ŷ)² — mean squared error.
When you assume y = f(x;θ) + ε where ε is Gaussian noise, maximizing the likelihood
of observing the training data is exactly equivalent to minimizing the sum of squared errors.
MSE is not chosen arbitrarily — it's the natural loss for Gaussian error models.

---

### Q2. A spam classifier outputs P(spam)=0.95 for an email that is NOT spam. How should cross-entropy penalize this?

**Answer:** Heavily. Cross-entropy loss = -(0×log(0.95) + 1×log(0.05)) = -log(0.05) ≈ 3.0.
The model was 95% confident in the wrong class. Compare to an uncertain prediction
of 0.5: loss = -log(0.5) ≈ 0.69. The confident wrong prediction gets ~4.3× more penalty.
This is exactly the right behavior — confidently wrong should hurt much more than uncertain.

---

### Q3. Why does feature standardization help gradient descent converge faster?

**Answer:** Without standardization, features at different scales cause the loss surface to
be elongated (an oval). Gradient descent on an oval bounces back and forth inefficiently.
After standardization (mean=0, std=1 for all features), the loss surface is more spherical —
gradients point more directly toward the minimum and convergence is much faster.

---

### Q4. What is the difference between P(A|B) and P(B|A)?

**Answer:** These are completely different quantities. P(spam | "FREE MONEY") might be 0.92,
while P("FREE MONEY" | spam) might be 0.15 (most spam doesn't say FREE MONEY).
Confusing these is called the "prosecutor's fallacy." Bayes' theorem is the correct
way to convert between them using the prior P(spam) and evidence P("FREE MONEY").

---

## Hands-On Practice Tasks

### Task 1 — Bayes' Theorem: The Medical Test Problem

```python
import numpy as np
import matplotlib.pyplot as plt

def bayes_update(prior, sensitivity, specificity):
    """
    prior:        P(disease)
    sensitivity:  P(positive | disease)
    specificity:  P(negative | no disease)  → false_positive_rate = 1 - specificity
    """
    false_positive_rate = 1 - specificity
    
    # P(positive) = P(pos|disease)*P(disease) + P(pos|no disease)*P(no disease)
    p_positive = sensitivity * prior + false_positive_rate * (1 - prior)
    
    # Bayes: P(disease | positive)
    posterior = (sensitivity * prior) / p_positive
    return posterior

# Cancer screening example
print("=== CANCER SCREENING ===")
print(f"Disease prevalence (prior): 0.001")
print(f"Test sensitivity: 0.99")
print(f"Test specificity: 0.99")
posterior = bayes_update(prior=0.001, sensitivity=0.99, specificity=0.99)
print(f"P(cancer | positive test): {posterior:.4f} = {posterior:.1%}")
print(f"COUNTER-INTUITIVE: Only {posterior:.1%} chance despite 99% accurate test!")
print()

# How does prior (disease prevalence) affect posterior?
priors = np.linspace(0.001, 0.5, 100)
posteriors = [bayes_update(p, 0.99, 0.99) for p in priors]

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(priors * 100, [p * 100 for p in posteriors])
plt.xlabel('Disease prevalence (%)')
plt.ylabel('P(disease | positive) (%)')
plt.title('Posterior vs Prior — 99% accurate test')
plt.axhline(50, color='r', linestyle='--', label='50% threshold')
plt.legend()

# How many positive tests does it take to convince us?
plt.subplot(1, 2, 2)
prior = 0.001
posteriors_seq = [prior]
for _ in range(5):
    prior = bayes_update(prior, 0.99, 0.99)  # update with each positive test
    posteriors_seq.append(prior)
plt.plot(range(len(posteriors_seq)), [p*100 for p in posteriors_seq], 'bo-', ms=8)
plt.xlabel('Number of positive tests')
plt.ylabel('P(disease) (%)')
plt.title('Sequential Updates (starting from 0.1%)')
plt.tight_layout()
plt.savefig('bayes.png', dpi=100, bbox_inches='tight')

print("How many positive tests to be >99% sure?")
for n in range(1, 10):
    p = 0.001
    for _ in range(n):
        p = bayes_update(p, 0.99, 0.99)
    print(f"  {n} positive tests → {p:.2%}")
    if p > 0.99:
        print(f"  → Need at least {n} tests!"); break
```

---

### Task 2 — MLE in Action: Derive Mean as the MLE of Gaussian

```python
import numpy as np
from scipy.optimize import minimize_scalar
import matplotlib.pyplot as plt

# Dataset: heights of 20 students
np.random.seed(42)
true_mean = 175.0  # cm
true_std  = 10.0
data = np.random.normal(true_mean, true_std, 20)

def negative_log_likelihood(mu, data, sigma=10.0):
    """Negative log-likelihood of Gaussian with known sigma."""
    n = len(data)
    return 0.5 * n * np.log(2 * np.pi * sigma**2) + np.sum((data - mu)**2) / (2 * sigma**2)

# Plot NLL vs mu — minimum should be at the sample mean
mu_range = np.linspace(160, 190, 200)
nll_values = [negative_log_likelihood(mu, data) for mu in mu_range]

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(mu_range, nll_values)
plt.axvline(data.mean(), color='r', linestyle='--', label=f'Sample mean = {data.mean():.2f}')
plt.xlabel('μ'); plt.ylabel('Negative Log-Likelihood')
plt.title('MLE: Minimize NLL = Find Sample Mean')
plt.legend()

# Find MLE numerically
result = minimize_scalar(negative_log_likelihood, args=(data,), bounds=(150, 200), method='bounded')
print(f"True mean:    {true_mean:.2f}")
print(f"Sample mean:  {data.mean():.2f}")
print(f"MLE (numeric): {result.x:.2f}")
print("All three should be nearly identical — this PROVES mean = MLE for Gaussian")

# WHY THIS MATTERS FOR ML:
print("\nThis is why MSE loss = assume Gaussian noise.")
print("Minimizing MSE = finding MLE under Gaussian assumption.")
```

---

### Task 3 — Cross-Entropy: Feel Why It's the Right Loss

```python
import numpy as np

def cross_entropy(y_true, y_pred_prob):
    eps = 1e-15
    p = np.clip(y_pred_prob, eps, 1 - eps)
    return -(y_true * np.log(p) + (1 - y_true) * np.log(1 - p))

# Compare MSE vs Cross-Entropy for classification
predictions = np.linspace(0.01, 0.99, 100)

mse_when_true   = (1 - predictions)**2
ce_when_true    = cross_entropy(1, predictions)

mse_when_false  = (0 - predictions)**2
ce_when_false   = cross_entropy(0, predictions)

import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(predictions, mse_when_true, 'b-', label='MSE (true label=1)')
axes[0].plot(predictions, ce_when_true, 'r-', label='CE (true label=1)')
axes[0].set_xlabel('Predicted probability'); axes[0].set_ylabel('Loss')
axes[0].set_title('Loss when true label = 1')
axes[0].legend()

axes[1].plot(predictions, mse_when_false, 'b-', label='MSE (true label=0)')
axes[1].plot(predictions, ce_when_false, 'r-', label='CE (true label=0)')
axes[1].set_xlabel('Predicted probability')
axes[1].set_title('Loss when true label = 0')
axes[1].legend()

plt.tight_layout()
plt.savefig('ce_vs_mse.png', dpi=100, bbox_inches='tight')

# Key observation:
print("CE loss at p=0.99 when true=1:", cross_entropy(1, 0.99).round(4))  # ~0.01, small
print("CE loss at p=0.01 when true=1:", cross_entropy(1, 0.01).round(4))  # ~4.6, HUGE
print("MSE loss at p=0.99 when true=1:", ((1-0.99)**2).round(4))          # 0.0001, tiny
print("MSE loss at p=0.01 when true=1:", ((1-0.01)**2).round(4))           # 0.9801, moderate")
print("\nCE punishes confident wrong predictions MUCH more than MSE.")
print("This creates stronger gradient signal = faster learning from mistakes.")
```

---

## What Top 1% Engineers Know

**1. Base rate blindness is the most common statistical mistake in ML.**
People see "99% accurate model" and think it's great. They forget: if 99% of your data
is one class, a dumb classifier achieves 99% by predicting that class always. ALWAYS check
class balance before evaluating a model.

**2. Cross-entropy gives you calibrated probabilities — MSE does not.**
When you minimize cross-entropy for classification, the model's output probabilities
converge to the true class probabilities. When you use MSE for classification, the
probabilities are not calibrated. This matters for any application that uses the probability
value (fraud risk score, medical diagnosis confidence).

**3. Conditional probability confusion causes real-world disasters.**
P(positive test | cancer) ≠ P(cancer | positive test). This confusion (prosecutor's fallacy)
has sent innocent people to prison and caused unnecessary medical interventions. When you see
any conditional probability, ask explicitly: "what's the condition, and what's being conditioned on?"
