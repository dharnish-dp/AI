# 11.4 — Creating New Features From Existing Ones

**One-sentence idea:** you can combine features you already have into a new one that states a pattern more directly than the raw numbers do — and deciding to make that combination is a human insight, not something the model does for you.

**Builds on:** [11.3 — Encoding Categories](03-encoding-categories.md)

## The picture

```
   two existing features            one NEW feature, computed from them

   sqft         bedrooms            sqft_per_bedroom  =  sqft / bedrooms
   ─────────────────────            ──────────────────────────────────
   1500            3        ──▶              500.0
   2400            4        ──▶              600.0
    900            2        ──▶              450.0

   the model never sees "sqft" and "bedrooms" combine this way
   on its own — a human decided this RATIO was worth computing
   and handed it to the model as if it were just another column
```

## The everyday version

- Sometimes the *relationship* between two features carries more signal than either feature alone.
- A 3,000 sqft house with 2 bedrooms and a 900 sqft house with 2 bedrooms are very different homes — "bedrooms" alone can't tell them apart, and neither can "sqft" alone. But `sqft / bedrooms` ("how much room per bedroom") captures exactly the distinction that matters.
- This is no different in spirit from how a real-estate agent already thinks: not just "how big" or "how many rooms," but "how spacious does each room feel" — a single number that blends two raw measurements into one that speaks more directly to the actual pattern.
- Other common examples: `price / sqft` ("price per square foot"), `debt / income` ("debt-to-income ratio"), `weight / height²` (BMI). In every case, the raw ingredients existed already — the new feature is just a deliberate combination of them.

## This is a human step, not a model step

- [11.1](01-what-a-feature-is.md) already drew this line: the model only ever searches for the best weights over whatever feature vector it's handed. It never invents a new column on its own.
- A linear model in particular ([6.2 — Linear Regression](../06-linear-and-logistic-regression/02-linear-regression.md)) can only combine features by *adding* weighted copies of them — it cannot discover on its own that dividing sqft by bedrooms is the useful move. If that ratio matters, a human has to compute it and hand it over as its own feature.
- This is why feature creation sits squarely in this module's territory, not the model's: it's judgment about the *problem* — what "spaciousness" or "affordability" means in the real world — applied before training ever starts, the same way choosing which properties to measure at all was a human call in [11.1](01-what-a-feature-is.md).
- A created feature is still just a feature once it exists: it gets its own slot in the vector, benefits from scaling ([11.2](02-scaling.md)) exactly like any other numeric feature, and gets its own weight during training ([6.1](../06-linear-and-logistic-regression/01-what-a-weight-is.md)).

## From words to math

| Plain English | Form | Meaning |
|---|---|---|
| two existing features | `x_sqft`, `x_bedrooms` | already in the input vector |
| a human-chosen combination | `x_new = x_sqft / x_bedrooms` | a new column, computed once, before training |
| the model's view of `x_new` | just another `xᵢ` | gets its own weight `wᵢ`, same as every other feature |

Nothing about the model's math changes — `ŷ = w · x + b` from [6.1](../06-linear-and-logistic-regression/01-what-a-weight-is.md) still holds. The only thing that changed is what's *inside* `x` before it ever reaches the model.

**Check yourself:** You have `total_spent` and `number_of_visits` for each customer. What new feature could you compute from these two that might be more predictive of "is this a big spender" than either raw column alone, and why would it help a linear model specifically?

**Next:** Module 11 complete. Continue to Module 12 — Neural Networks From Scratch (see [00-course-map.md](../00-course-map.md); not yet rewritten in this format).
