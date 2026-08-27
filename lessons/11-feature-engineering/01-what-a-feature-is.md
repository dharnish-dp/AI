# 11.1 — What a Feature Is

**One-sentence idea:** a feature is one measured property of a thing, turned into one entry in the input vector — and deciding which properties to measure is a human job, not the model's.

**Builds on:** [6.4 — Reading a Trained Model's Coefficients](../06-linear-and-logistic-regression/04-reading-a-trained-models-coefficients.md)

## The picture

```
   THE RAW THING                    THE FEATURE VECTOR
   a house                          x = [ x₁, x₂, x₃ ]

   "1500 sqft,                          │    │    │
    3 bedrooms,                         ▼    ▼    ▼
    built 2009"          ──▶        [1500,   3,  15]
                                       │      │    │
                                     sqft  bedrooms age

   each measured property  →  one number  →  one fixed slot in x
   a feature is the PROPERTY. x₁ is the NUMBER that property became.
```

## The everyday version

- You've been using the word "feature" informally since [2.1 — What Is a Vector](../02-vectors-and-matrices/01-what-is-a-vector.md), where a vector was "a list of numbers describing one thing." This lesson makes it precise.
- A **feature** is one specific, measurable property of whatever you're describing — "square footage," "number of bedrooms," "age of the house."
- When you measure that property for one actual house, you get one number — and that number occupies one fixed position in the feature vector, every single time.
- [6.1 — What a Weight Is](../06-linear-and-logistic-regression/01-what-a-weight-is.md) already depended on this: a model can only attach *one weight per feature* because each feature is a stable, well-defined slot. If "bedrooms" was sometimes in position 1 and sometimes in position 3, no single weight could learn what it means.

## Choosing features is not the model's job

- A model is extremely good at one narrow task: given a fixed vector of numbers, find the best weights. That's it.
- The model has no say in *which* properties get measured, or how a messy real-world thing (a house, a customer, an email) gets turned into that vector in the first place.
- That translation step — deciding "square footage matters, but the seller's astrological sign probably doesn't" — is entirely a human judgment call, made *before* training ever starts.
- This is the skill this module is about: **feature engineering** is the craft of choosing and shaping the raw numbers a model is allowed to see. A model trained on bad features cannot rescue itself — no amount of gradient descent from [Module 5](../05-how-machines-learn/01-what-training-actually-does.md) invents a measurement nobody collected.

## A feature vs. a value

It's easy to blur these two, so keep them separate:

| Term | What it is | Example |
|---|---|---|
| **feature** | the *property* — a column, a slot, a name | "square footage" |
| **value** | one specific *number* that property takes, for one example | `1500`, for this one house |
| **feature vector** | all of one example's values, in a fixed order | `[1500, 3, 15]` |

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| the *i*-th feature's value, for example *j* | `x⁽ʲ⁾ᵢ` | one number, one slot, one house |
| the full feature vector for example *j* | `x⁽ʲ⁾` | `[x⁽ʲ⁾₁, x⁽ʲ⁾₂, ..., x⁽ʲ⁾ₙ]` — everything measured about that one example |
| the set of properties chosen before training | — | fixed for every example; this is what "feature engineering" decides |

Nothing here is new notation — it's the same `x` from [1.2 — What Is a Model](../01-ml-mindset/02-what-is-a-model.md), now with a name for what fills each slot.

**Check yourself:** A dataset has columns "height," "weight," and "patient_id." Which of these is a feature in the sense this lesson means, and which one almost certainly should be left out of the model's input vector — and why?

**Next:** [11.2 — Scaling](02-scaling.md)
