# 7.2 — How a Tree Picks Its Questions

**One-sentence idea:** at every node, a tree tries every possible yes/no question and keeps the one that makes the two resulting groups as "pure" — as close to all-one-class — as possible.

**Builds on:** [7.1 — A Decision Tree Is 20 Questions](01-a-decision-tree-is-20-questions.md)

## The picture

```
   10 loan applicants: 3 defaulted ("bad"), 7 paid back ("good")

   BEFORE any split — one messy pile:
   [bad bad bad good good good good good good good]     ← mixed, "impure"

   Try the question:  "income > 50k?"

        income ≤ 50k                    income > 50k
   ┌──────────────────────┐        ┌──────────────────────┐
   │ bad bad bad good     │        │ good good good good   │
   │  (3 bad, 1 good)     │        │ good good              │
   │  still mixed         │        │  (0 bad, 6 good)       │
   └──────────────────────┘        │  PERFECTLY PURE! ✓     │
                                    └──────────────────────┘

   this question sorted almost everyone into clean, single-class piles
   → a GOOD question. a question that leaves both piles equally mixed
     → a USELESS question, even if it "does something"
```

## The everyday version

- Imagine sorting a junk drawer by asking one question at a time: "is it metal?" A great question puts almost all the screws in one pile and almost all the rubber bands in the other. A bad question splits screws and rubber bands evenly into both piles — you've done work and learned nothing.
- A tree needs a number that scores "how mixed is this pile" so it can compare candidate questions and pick the best one. That number is called **impurity**.
- At every node, the tree:
  - Tries every feature, and every possible threshold for that feature (every place it could draw the line).
  - For each candidate question, measures how impure the two resulting piles are.
  - Picks whichever question shrinks impurity the most, compared to the pile before splitting.
- This happens over and over, at every node, all the way down — it's a **greedy** search: at each node it just grabs whatever question helps most *right now*, never looking further ahead.

## Gini impurity: the score itself

- **Gini impurity** answers: "if I picked one random item from this pile, what's the chance I'd misclassify it if I guessed based on the pile's own class mix?"
- A pile that's 100% one class: impurity = 0 — no mixing, no chance of a wrong guess.
- A pile split 50/50 between two classes: impurity is at its worst — maximum confusion.
- Worked example, the "income > 50k?" split from the picture above:

```
PARENT (3 bad, 7 good, so p_bad = 0.3, p_good = 0.7):
  Gini = 1 - (0.3² + 0.7²) = 1 - (0.09 + 0.49) = 0.42

LEFT child, income ≤ 50k (3 bad, 1 good):
  Gini = 1 - (0.75² + 0.25²) = 1 - (0.5625 + 0.0625) = 0.375

RIGHT child, income > 50k (0 bad, 6 good):
  Gini = 1 - (0.0² + 1.0²) = 0.0                     ← perfectly pure

WEIGHTED impurity after the split (weight each child by its share of the 10 samples):
  (4/10)×0.375 + (6/10)×0.0 = 0.15

GINI REDUCTION  =  0.42 (before)  −  0.15 (after)  =  0.27
```

That `0.27` is the actual number the tree computes for this candidate question — and for every other candidate question at this node — before keeping whichever one gives the biggest reduction.

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| fraction of the node's samples that are class `i` | `pᵢ` | class proportions at this node |
| "how mixed is this node" | `Gini = 1 - Σ pᵢ²` | 0 = pure, higher = more mixed |
| impurity after splitting, weighted by pile size | `Σₖ (nₖ/n) · Gini(k)` | average the children's impurity, weighting the bigger child more |
| the number the tree actually maximizes | `Gini(parent) − Σₖ (nₖ/n)·Gini(k)` | **Gini reduction** — pick the question with the biggest value |

```python
def gini(counts):
    total = sum(counts)
    return 1 - sum((c / total) ** 2 for c in counts)

parent = gini([3, 7])                     # 0.42
left, right = gini([3, 1]), gini([0, 6])  # 0.375, 0.0
weighted = (4/10) * left + (6/10) * right # 0.15
print(parent - weighted)                  # 0.27 — matches the hand computation
```

An equivalent option, `entropy` (from information theory), scores impurity in "bits of uncertainty" instead of Gini's probability-squared formula — the two almost always agree on which question wins; Gini is just cheaper to compute (no logarithm), so it's the more common default.

**Check yourself:** A node has 8 samples, all the same class. What is its Gini impurity, and could any question possibly improve on it?

**Next:** [7.3 — Why a Single Tree Overfits](03-why-a-single-tree-overfits.md)
