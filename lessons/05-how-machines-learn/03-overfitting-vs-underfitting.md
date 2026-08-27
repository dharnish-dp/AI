# 5.3 — Overfitting vs. Underfitting

**One-sentence idea:** a model can fail in two opposite ways — by not learning enough from the data, or by memorizing it too specifically to generalize.

**Builds on:** [5.2 — Gradient Descent, Step by Step](02-gradient-descent-step-by-step.md)

## The picture

```
   UNDERFIT                GOOD FIT                 OVERFIT
   (too simple)          (learned the pattern)    (memorized the noise)

    y│  x  x               y│  x  x                y│  x    x
     │ x ────── x           │ x  ╱───╲ x            │ x╲  ╱╲╱  x
     │x   x   x             │x  ╱     ╲x             │x ╲╱  ╲  ╱x
     │  x   x               │ ╱   x    ╲             │   ╲x  ╲╱
     └──────────▶ x         └──────────▶ x           └──────────▶ x

   misses the trend        follows the trend       chases every single
   on BOTH training         well; small,             point, including
   and new data             reasonable miss          random noise
```

## The everyday version

Imagine a student preparing for an exam by studying past papers.

- **Underfitting:** the student barely studies and doesn't even learn the general patterns. They do badly on both the practice papers and the real exam — they never learned enough to begin with.
- **Overfitting:** the student memorizes the exact wording and answers of every past paper, word for word, without understanding the concepts. They ace the practice papers perfectly — but the real exam asks the same concepts in different wording, and the student is lost, because they never learned the *pattern*, just the *specific examples*.

The goal is the middle ground: learning the actual underlying pattern well enough to handle new examples the model has never seen before.

## Why this matters for training

Every model in this course is trained on some examples and later judged on new ones it hasn't seen.

- A model that performs **great on training, poorly on new data** has **overfit** — it memorized instead of generalizing.
- A model that performs **poorly on both** has **underfit** — it never learned the pattern, often because it isn't complex enough or wasn't trained long enough.

## From words to math

This is why you'll see two numbers reported side by side, never just one:

```
   L_train   =   loss on the exact data used to train the weights
   L_test    =   the same loss formula, evaluated on examples the
                 weights have never seen

   generalization gap   =   L_test  -  L_train
```

| Gap | Reads as |
|---|---|
| near zero | model generalized about as well as it fit — healthy |
| large and positive (`L_train` low, `L_test` high) | the numeric signature of **overfitting** |

**Check yourself:** A model gets 99% accuracy on the exact data it trained on, but only 60% accuracy on new data it's never seen. Is that overfitting or underfitting?

**Next:** Module 5 complete — Modules 1 through 5 (the math and training foundations) are now fully rewritten. Continue to Module 6 — Linear & Logistic Regression (see [00-course-map.md](../00-course-map.md); not yet rewritten in this format).
