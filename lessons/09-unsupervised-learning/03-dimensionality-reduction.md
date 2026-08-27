# 9.3 — Dimensionality Reduction

**One-sentence idea:** dimensionality reduction squeezes many features down to a few by finding the direction the data is most spread out along, and keeping mainly that.

**Builds on:** [9.2 — Clustering](02-clustering.md)

## The picture

```
   A cloud of 2D points, elongated diagonally:

     y│    ●
      │  ●   ●          the data barely varies PERPENDICULAR
      │●   ●   ●   ●     to the diagonal — almost all the spread
      │  ●   ●            is ALONG it
      │●   ●
      └──────────────▶ x

   Draw the one line that follows the elongation, then
   project every point straight onto it (drop a perpendicular):

     y│    ●
      │  ●╲  ●
      │●   ╲  ●   ●  ───▶  best-fit line, PC1
      │  ●  ╲●
      │●     ╲
      └──────────────▶ x

   Each point's shadow on that line is its 1D summary —
   you threw away the perpendicular direction, which barely
   mattered anyway.
```

## The everyday version

- Imagine describing every person in a room using 50 measurements — height, arm length, shoe size, shoulder width, and so on.
- Many of those numbers move together: someone tall usually also has long arms and big feet. You don't need all 50 numbers to capture most of what's *actually* different between people — a lot of that variation collapses into one underlying idea, roughly "overall size."
- Dimensionality reduction finds that one (or few) underlying direction that explains most of the differences between examples, and describes each example using just its position along that direction, instead of all 50 original numbers.
- You lose some detail — the small, perpendicular differences — but keep almost everything that actually varied.

## Why "direction of greatest spread" is the right thing to keep

- Recall variance from [4.2](../04-probability-and-statistics/02-mean-and-variance.md): it measures how far, on average, values stray from their center — squared, so it only grows, never cancels out.
- A direction where the data has **large** variance is a direction where examples genuinely differ from each other — that's exactly the information worth keeping.
- A direction where the data has **near-zero** variance is a direction where almost every example looks the same — keeping it tells you almost nothing about how examples differ, so dropping it costs you almost nothing.
- **Principal Component Analysis (PCA)** is the method that finds this "direction of greatest spread" precisely, then the next-best direction perpendicular to it, and so on — each one called a **principal component**.

## What you're trading away

- Keep only the top 1-2 components → data becomes easy to plot and eyeball, but you've thrown away every difference that lived in the dropped directions.
- Keep enough components to cover, say, 95% of the total variance → you compress the data a lot while keeping almost all the real differences between examples.
- This trade-off is the same "don't throw away signal, don't keep noise" spirit as [5.3](../05-how-machines-learn/03-overfitting-vs-underfitting.md) — except here there's no label to check against, so "how much spread survives" is the only yardstick you have.

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| direction of greatest spread | `PC1` (1st principal component) | the single direction along which the data's variance is largest |
| next-best direction, at right angles to PC1 | `PC2` | the direction of largest remaining variance, once PC1's is accounted for |
| a point's summary along one direction | projection | drop a perpendicular from the point onto the direction, keep just that position |
| how much of the total spread a component keeps | `explained_variance_ratio` | that component's variance, divided by the total variance across all directions |

```
   original point x  (many numbers)
          │
          │  project onto PC1 (and PC2, PC3, ... if keeping more)
          ▼
   compressed point  (few numbers) — the part of x that actually varied
```

Choosing "how many components to keep" is choosing a point on the same underlying trade-off as everywhere else in this course: fewer numbers is simpler and cheaper, but every dropped component is spread you've agreed to stop distinguishing between examples on.

**Check yourself:** If a dataset's second principal component has an explained-variance ratio close to 0%, what does that tell you about the data, and is it safe to drop that direction?

**Next:** Module 9 complete. Continue to Module 10 — Model Evaluation (see [00-course-map.md](../00-course-map.md); not yet rewritten in this format).
