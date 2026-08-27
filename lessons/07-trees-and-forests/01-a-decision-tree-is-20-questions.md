# 7.1 — A Decision Tree Is 20 Questions

**One-sentence idea:** a decision tree predicts by asking a sequence of yes/no questions about the features, each one narrowing down the answer, until it lands on a prediction.

**Builds on:** [6.4 — Reading a Trained Model's Coefficients](../06-linear-and-logistic-regression/04-reading-a-trained-models-coefficients.md)

## The picture

```
                     Is sqft > 1500?
                    ╱               ╲
                 YES                  NO
                  │                    │
        Is bedrooms > 3?      Is location = "downtown"?
         ╱          ╲              ╱              ╲
       YES           NO          YES               NO
        │             │            │                │
   $480,000      $390,000     $310,000          $240,000
   (a leaf)       (a leaf)     (a leaf)           (a leaf)

   every branch = a question       every leaf = a final prediction
   one house walks down exactly ONE path, root to leaf
```

## The everyday version

- This is the "20 Questions" game: narrow down an unknown thing by asking a sequence of yes/no questions, each one splitting the remaining possibilities in half (or close to it).
- A decision tree does the same thing to a dataset instead of a mystery object:
  - It asks a question like "is `sqft` greater than 1500?"
  - Based on the answer, it goes left or right.
  - It asks another question there.
  - It keeps going until it reaches a **leaf** — a final prediction, with no more questions left to ask.
- Each question is always simple: one feature, compared to one threshold ("is `X` greater than some number?" or "is `X` equal to some category?"). No feature ever gets combined with another feature inside a single question — that simplicity is exactly what makes a tree easy to read out loud, one branch at a time.
- Every internal box in the diagram above is a question (called a **node**). Every box with a dollar amount is a leaf — the tree has stopped asking questions and is just handing back a number.

## Why this is different from everything in Module 6

- Linear and [logistic regression](../06-linear-and-logistic-regression/03-logistic-regression.md) combine *every* feature at once, in one formula, weighted and summed together — a [weight](../06-linear-and-logistic-regression/01-what-a-weight-is.md) on `sqft` always applies, everywhere, the same way.
- A tree instead looks at features **one at a time, in sequence**, and which feature it checks *next* can depend on the answers so far. Two different houses can be judged by completely different questions if they land in different branches.
- This means a tree can naturally represent "sqft matters a lot for cheap houses but barely matters for downtown condos" — a pattern a single straight line cannot bend to fit, but a tree captures for free just by branching differently in different regions.

## From words to math

A trained tree is really just a nested set of rules, and predicting for one example means walking the tree:

| Plain English | What the tree does |
|---|---|
| Start at the top | begin at the **root** node |
| Ask this example's value for one feature | compare it to the node's threshold |
| Go the way the answer points | move to the matching child node |
| Repeat until no questions remain | stop at a **leaf** |
| Read off the answer | the leaf's stored value is the prediction |

```
predict(x):
    node ← root
    while node is not a leaf:
        if x[node.feature]  >  node.threshold:
            node ← node.right_child
        else:
            node ← node.left_child
    return node.value          ← the leaf's prediction
```

A leaf's stored `value` is nothing fancy: for regression it's the **average** of the training labels that ended up in that leaf; for classification it's the **majority class** (or the class proportions) among the training examples that landed there. The next lesson covers exactly how the tree decides *which* question to ask at each node.

**Check yourself:** A house has `sqft = 1200` and `location = "downtown"`. Walking the tree in the picture above, which leaf does it land in, and what's the predicted price?

**Next:** [7.2 — How a Tree Picks Its Questions](02-how-a-tree-picks-its-questions.md)
