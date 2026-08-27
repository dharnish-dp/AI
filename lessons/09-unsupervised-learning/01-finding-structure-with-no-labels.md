# 9.1 — Finding Structure With No Labels

**One-sentence idea:** unsupervised learning is what's left when you hand a model a pile of examples with no answer key at all, and ask it to notice whatever structure is already sitting inside the data.

**Builds on:** [1.3 — Types of Learning](../01-ml-mindset/03-types-of-learning.md)

## The picture

```
   SUPERVISED (Modules 6-8)              UNSUPERVISED (this module)

   x₁ → 320,000  ← answer attached       x₁ = (1500 sqft, 3bd, ...)
   x₂ → 480,000  ← answer attached       x₂ = (2200 sqft, 4bd, ...)
   x₃ →  ?????   ← model must guess      x₃ = ( 900 sqft, 1bd, ...)
                                          ...no answers anywhere...

   goal: match the known answers          goal: notice that x₁,x₂ cluster
   on new x's you haven't seen yet         together and x₃ sits apart —
                                            structure the data ALREADY has
```

## The everyday version

- Imagine dumping a box of 500 unsorted photos on a table with no captions, no dates, no folders — just the photos.
- Nobody tells you "these 50 are beach trips" or "these 30 are birthdays." There's no answer key to check yourself against.
- But you can still *do* something useful: spread them out and notice that some naturally look alike — similar colors, similar settings, similar people — and start piling them into groups.
- That's the entire job of unsupervised learning: **given only `x`, find whatever pattern was already there**, with nobody confirming whether you got it "right."

## Why "right" means something different here

- In supervised learning ([Module 6](../06-linear-and-logistic-regression/02-linear-regression.md)), "good" has a precise meaning: predictions close to the known answer, measured by a loss like squared error.
- In unsupervised learning, there is no known answer to be close to — so "good" has to mean something else entirely, defined case by case:
  - For grouping similar things together (**clustering**, [9.2](02-clustering.md)): points inside a group should sit close to each other, and far from points in other groups.
  - For compressing many features into fewer (**dimensionality reduction**, [9.3](03-dimensionality-reduction.md)): the compressed version should preserve as much of the data's real shape as possible.
- Both of these are still optimization problems with a number to make small or large — just not the "match the label" kind from earlier modules.

## Where this shows up

- "Segment our customers into groups" — no pre-existing groups exist to label examples with.
- "These 10,000 product listings have 200 columns each — compress them to something a human can look at."
- Both are unsupervised because the raw data (`x`) is all you're given; no `y` was ever collected.

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| the dataset | `{x₁, x₂, ..., xₙ}` | just feature vectors — no labels attached to any of them |
| what supervised learning has, that this doesn't | `yᵢ` | there is no `yᵢ` anywhere in this module |
| what the model is judged by instead of loss-vs-label | task-specific objective | e.g. "distance to nearest group center" (9.2) or "variance preserved after compressing" (9.3) |

This is exactly the middle branch of the fork in [1.3](../01-ml-mindset/03-types-of-learning.md): the training data is just `x`, with no `y` at all, and the model's job is to expose structure hiding inside the `x`'s themselves.

**Check yourself:** A dataset of 10,000 news articles has no topic labels attached. Grouping them into "sports," "politics," "tech," etc. purely from the text itself — why is this unsupervised rather than supervised, even though the resulting groups look like labels?

**Next:** [9.2 — Clustering](02-clustering.md)
