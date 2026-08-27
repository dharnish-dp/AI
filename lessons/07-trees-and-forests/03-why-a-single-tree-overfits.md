# 7.3 — Why a Single Tree Overfits

**One-sentence idea:** if you let a tree keep asking questions until every leaf is perfectly pure, it stops learning general patterns and starts memorizing individual training examples.

**Builds on:** [7.2 — How a Tree Picks Its Questions](02-how-a-tree-picks-its-questions.md)

## The picture

```
   SHALLOW TREE (a few questions)     UNCONSTRAINED TREE (questions forever)

   Is sqft > 1500?                    Is sqft > 1523?
   ├── YES → $480k                    ├── YES → Is age = 14?
   └── NO  → $310k                    │         ├── YES → Is bedrooms = 3.5?
                                       │         │         └── ... → $481,204
   2 questions, 2 broad leaves        │         └── NO  → ...
   each leaf = many houses            └── NO  → Is location = "12 Elm St"?
   averaged together                            └── ... → one house, exactly

   general pattern, some error        one leaf per training example,
                                       zero error — but zero pattern learned
```

## The everyday version

- Recall [5.3 — Overfitting vs. Underfitting](../05-how-machines-learn/03-overfitting-vs-underfitting.md): the student who memorizes every past exam's exact wording aces practice but is lost on the real exam, because they never learned the underlying pattern — just the specific examples.
- A tree with no limit on how many questions it can ask is exactly that student:
  - It keeps splitting, and splitting again, chasing every last bit of impurity reduction.
  - Eventually a leaf can contain just *one* training example — at that point the tree isn't asking "is this house in the $300–400k range?" anymore, it's effectively asking "is this **exactly** house #347?"
  - Training accuracy hits 100% — every training example gets its own leaf, so it's predicted perfectly.
  - But a brand-new house has never been seen before, so it doesn't match any of those hyper-specific leaves well — test accuracy suffers.
- This is the training/test gap from [5.3](../05-how-machines-learn/03-overfitting-vs-underfitting.md), and a tree is one of the fastest models in this course to fall into it, because nothing stops it from splitting until the training data is memorized exactly.

## Why trees are especially prone to this

- A tree's questions are chosen **greedily**, one at a time, always chasing whatever helps the *training* impurity right now — with no built-in sense of "this split might just be fitting noise."
- Deep in the tree, nodes hold fewer and fewer training examples. A split based on 3 leftover examples can easily be splitting on pure coincidence — noise, not signal — but the tree has no way to tell the difference from a genuinely useful split.
- The result is **high variance**: retrain the same unconstrained tree on a slightly different sample of the same data, and you can get a wildly different tree, because tiny differences in which noisy examples show up change which "coincidental" splits look best.

## Controlling it: give the tree a reason to stop

The fix is to stop the tree before it reaches that memorized, one-example-per-leaf state:

| Hyperparameter | What it limits | Too high | Too low |
|---|---|---|---|
| `max_depth` | how many questions deep the tree can go | overfits | underfits |
| `min_samples_leaf` | how few examples a leaf is allowed to end with | underfits | overfits |
| `min_samples_split` | how few examples a node needs before it's allowed to split at all | underfits | overfits |

```
tree_deep    = DecisionTreeClassifier()                       # no limit
tree_shallow = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5)

tree_deep:    train accuracy ≈ 1.00,  test accuracy ≈ 0.79   ← big gap = overfit
tree_shallow: train accuracy ≈ 0.89,  test accuracy ≈ 0.87   ← small gap = healthy
```

## From words to math

The generalization gap from [5.3](../05-how-machines-learn/03-overfitting-vs-underfitting.md) applies directly:

```
generalization gap  =  L_test  -  L_train
```

For an unconstrained tree, `L_train → 0` (every leaf matches its training examples exactly) while `L_test` stays high — a large, positive gap, the numeric signature of overfitting. Limiting `max_depth` or raising `min_samples_leaf` trades a little bit of `L_train` (it's no longer zero) for a much smaller `L_test`, shrinking the gap.

**Check yourself:** Why does an unconstrained tree always reach 100% training accuracy (assuming no two identical feature-rows have different labels), no matter how complicated the true underlying pattern is?

**Next:** [7.4 — A Random Forest Is Many Trees Voting](04-a-random-forest-is-many-trees-voting.md)
