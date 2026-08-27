# 1.3 — Types of Learning

**One-sentence idea:** the three types of machine learning are told apart by one question — what does the model get to see while it's learning?

**Builds on:** [1.2 — What Is a Model](02-what-is-a-model.md)

## The picture

```
                  "Do I already know the right answer
                   for every example, up front?"

                              │
              ┌───────────────┼───────────────┐
              │               │               │
             YES              NO         NO, but there's a
       (answer key         (no answer     delayed reward
        attached to        key exists)    after a sequence
        every example)                    of actions
              │               │               │
              ▼               ▼               ▼
        SUPERVISED      UNSUPERVISED    REINFORCEMENT
        LEARNING        LEARNING        LEARNING
```

## The three cases

- **Supervised learning — you have the answer key.**
  Every example comes with the correct answer already attached: this house sold for $320,000; this email really was spam. The model's job is to get as close to those known answers as possible. This is by far the most common type, and almost everything early in this course is supervised.

- **Unsupervised learning — there is no answer key.**
  You just have a pile of examples with no labels at all. The model can't check itself against a "correct answer" because none exists. Instead it looks for structure that's already there — for example, noticing that customers naturally cluster into a few distinct groups, without you ever having told it what the groups should be.

- **Reinforcement learning — you only find out later, indirectly.**
  There's no per-example answer key. Instead, an agent takes actions in some environment and gets a reward or penalty afterward (win the game, don't win the game). It has to work out, over many attempts, which actions tend to lead to reward.

## From words to math

Each type just swaps out what the training data looks like — the `ŷ = f(x; θ)` shape from [1.2](02-what-is-a-model.md) doesn't change:

| Type | Training data looks like | What's being learned |
|---|---|---|
| Supervised | pairs `(x, y)` — input and true answer | `f` such that `f(x; θ) ≈ y` |
| Unsupervised | just `x`, no `y` at all | structure hiding inside the `x`'s themselves |
| Reinforcement | `(state, action, reward)` sequences | which actions tend to lead to higher total reward |

**Check yourself:** Sorting emails into spam / not spam, using a dataset where every past email is already labeled — which of the three is this? Grouping customers into segments with no pre-existing labels — which one is that?

**Next:** [1.4 — Training vs. Inference](04-training-vs-inference.md)
