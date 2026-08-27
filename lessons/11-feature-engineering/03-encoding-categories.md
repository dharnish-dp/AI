# 11.3 — Encoding Categories

**One-sentence idea:** since a model only accepts numbers, a category like "red" or "blue" has to be turned into 0/1 columns — one column per possible category — before it can enter the feature vector at all.

**Builds on:** [11.2 — Scaling](02-scaling.md)

## The picture

```
   ONE column of words                    THREE columns of 0/1

   color                                  color_Red  color_Green  color_Blue
   ─────                                  ─────────  ───────────  ──────────
   Red        ──────expand────▶               1            0            0
   Green                                       0            1            0
   Blue                                        0            0            1

   "Red" itself is not a number a model can          exactly one 1 per row —
   multiply by a weight — but "is it Red?"           "which category is this?"
   (1 or 0) is                                       asked once per category
```

## The everyday version

- Recall [11.1](01-what-a-feature-is.md): a feature has to be a number that lands in a fixed slot of the input vector. "Red," "Green," and "Blue" are not numbers — a model can't multiply "Red" by a weight the way it multiplies `1500` (sqft) by a weight.
- **One-hot encoding** solves this by replacing the single word-column with several new columns — one per possible category — each holding only a `0` or a `1`.
- For any one row, exactly one of these new columns is `1` ("this row's color IS this one") and the rest are `0` ("this row's color is NOT this one"). "One-hot" literally means: one column is "hot" (1), the rest are cold (0).
- Why not just assign Red=1, Green=2, Blue=3 and treat it as one ordinary number? Because that invents a fake ordering and fake distances that don't exist — it tells the model "Blue is three times Red" and "Green is exactly between Red and Blue," neither of which means anything for an unordered category like color.

## When the category actually has an order

- If the categories genuinely rank against each other — "Low," "Medium," "High" — assigning `0, 1, 2` (called **ordinal encoding**) is reasonable, because the fake ordering isn't fake anymore.
- The test: could you sensibly answer "is A more than B?" for every pair of categories? If yes, ordinal encoding is fine. If the categories are just different (colors, cities, product types), use one-hot instead.

## Where one-hot encoding starts to strain

- One-hot encoding adds one new column *per unique category*. A "color" feature with 3 values adds 3 columns — fine.
- A "zip code" feature with 10,000 unique values would add 10,000 mostly-zero columns — the feature vector balloons, and most of those columns are `0` for almost every row.
- This module doesn't need the fix for that case; just notice the pattern: one-hot encoding is the right tool for a *small* number of unordered categories, and it strains as that number grows large.

## From words to math

| Plain English | Symbol / form | Meaning |
|---|---|---|
| the original category column | `x ∈ {Red, Green, Blue}` | one slot, but not numeric — not usable directly |
| after one-hot encoding | `[x_Red, x_Green, x_Blue] ∈ {0,1}³` | three numeric slots, exactly one is `1` per row |
| the constraint every one-hot row satisfies | `x_Red + x_Green + x_Blue = 1` | exactly one category is true at a time |

Each new `0`/`1` column now behaves exactly like any other feature from [11.1](01-what-a-feature-is.md) — it can get its own weight, scaled or not, just like `sqft` or `bedrooms`.

**Check yourself:** A "size" feature has values "Small," "Medium," "Large," and a "brand" feature has values "Nike," "Adidas," "Puma." Which one is a better fit for ordinal encoding, and which one should stay one-hot — and why?

**Next:** [11.4 — Creating New Features From Existing Ones](04-creating-new-features.md)
