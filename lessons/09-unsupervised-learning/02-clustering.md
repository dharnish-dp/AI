# 9.2 — Clustering

**One-sentence idea:** clustering groups points by repeatedly assigning each one to its nearest center and then sliding each center to the middle of the points it just picked up, until nothing moves anymore.

**Builds on:** [9.1 — Finding Structure With No Labels](01-finding-structure-with-no-labels.md)

## The picture

```
   BEFORE (scattered points,           AFTER a few rounds of
   two guessed centers)                assign → recompute center

     x    x                              x    x
        x    ⊗c2                           x  │
   x  x                                  x  x  │
              x   x         ────▶             ╲│      ⊗c2
   ⊗c1    x                             ⊗c1    │  x   x
      x       x                            x   │x   x

   centers start almost anywhere        each point now belongs to its
                                         NEAREST center, and each center
                                         sits at the middle of its group
```

## The everyday version

- Imagine you're told to split a crowd of people into two lines, with no rule given for who goes where.
- A simple approach: pick two random meeting points, tell everyone "walk to whichever meeting point is closest to you," then once the lines form, move each meeting point to stand in the actual middle of the people who gathered there.
- Now some people are closer to the *other* line's new meeting point than before — so let them switch. Then re-find the middle of each line again.
- Repeat: **walk to nearest point → recompute the middle → walk to nearest point again** — until nobody switches lines anymore. That's k-means clustering, and "k" is just how many lines (groups) you decided to split into up front.

## The loop, spelled out

```
1. Pick k starting centers (often just k random points from the data)
2. ASSIGN — send every point to whichever center is currently nearest to it
3. RECOMPUTE — move each center to the average position of the points now assigned to it
4. Repeat steps 2-3
5. Stop once assignments stop changing between rounds
```

- Step 2 can only ever pull total distance down or leave it the same — you're always choosing the *nearest* center.
- Step 3 can only ever pull it down too — the average position is provably the single point that minimizes total squared distance to a fixed group of points, from [4.2](../04-probability-and-statistics/02-mean-and-variance.md)'s variance idea (variance is average squared distance from the mean — this loop is directly shrinking that quantity, group by group).
- Since the "how spread out is each group" score can only shrink or hold steady every round, and it can't go below zero, the loop has to settle down eventually.

## A loop you've seen before — with an important difference

- This "repeat an update until nothing changes" shape looks like [3.4](../03-rate-of-change-and-gradients/04-gradient-descent.md)'s gradient descent — both repeat a step until further steps stop helping.
- But k-means is **not** gradient descent. Gradient descent nudges weights a *small* step along a slope, checked one tiny move at a time. K-means's update is not a small nudge — recomputing a center as the exact average of its group jumps straight to the best possible center for that grouping, no slope or step size involved.
- Think of them as two different members of the same family — "iterate a fixed update rule until it stops changing" — rather than the same algorithm in disguise.

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| how spread out the groups are, total | `WCSS` | within-cluster sum of squared distances — every point's squared distance to *its own* group's center, added up |
| a group's center | `cₖ` | the average position of every point currently assigned to group `k` |
| assign step | `argmin_k ‖xᵢ - cₖ‖` | send point `xᵢ` to whichever center `cₖ` it's closest to |
| recompute step | `cₖ ← mean of points in group k` | slide the center to the middle of its current group |

```
repeat:  assign each point to its nearest cₖ
         cₖ ← average of the points now in group k
until:   no point switches groups
```

You still have to choose `k` (how many groups) yourself before running this — the algorithm never tells you the "right" number, only the best grouping *for the k you picked*.

**Check yourself:** Why does k-means always stop eventually, rather than looping forever?

**Next:** [9.3 — Dimensionality Reduction](03-dimensionality-reduction.md)
