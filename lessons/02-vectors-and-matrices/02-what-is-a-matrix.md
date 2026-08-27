# 2.2 — What Is a Matrix

**One-sentence idea:** a matrix is just a table of many vectors stacked together — one row per thing, same columns for all of them.

**Builds on:** [2.1 — What Is a Vector](01-what-is-a-vector.md)

## The picture

```
              sqft   bedrooms   age
   House1  [  1500      3        15  ]   ← one vector (from lesson 2.1)
   House2  [  1800      4        10  ]   ← another vector
   House3  [   900      2        30  ]   ← another vector
             ─────────────────────────
              ▲ same 3 columns for every row ▲

           = one matrix, 3 rows × 3 columns
```

## The everyday version

- A spreadsheet of house listings is a matrix.
- Every row is one house's vector; every column is the same property, measured across all houses.
- That's it — a matrix is a stack of vectors, all measuring the same properties, in the same order.
- Nothing new is happening here beyond "many of the vectors from the last lesson, side by side."

## Why you'd stack vectors like this

- If you had 10,000 houses, you would not want 10,000 separate variables named `house1`, `house2`, and so on.
- Putting them all into one table lets you talk about "all the houses" as a single object.
- As later lessons will show, it also lets a computer process all 10,000 of them in one operation instead of one at a time.

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| a matrix with `m` rows, `n` columns | `X ∈ ℝ^(m×n)` | "m by n" — rows first, columns second, always |
| one specific entry, row `i` column `j` | `Xᵢⱼ` | pick a row, pick a column, read that one number |

For the 3-house table above: `X ∈ ℝ^(3×3)`, and `X₂,₁ = 1800` — house 2's sqft, the 1st column.

```
Xᵢⱼ
 │└── column index (which property)
 └─── row index (which example)
```

`X.shape` in code returns exactly the `(m, n)` pair. This is the single most useful thing to check whenever ML code misbehaves — almost every crash in matrix code is `m`/`n` not matching what an operation expects.

**Check yourself:** If you have 500 emails, each described by `[word count, number of links, contains "free"?]`, what would the shape of that matrix be (how many rows, how many columns)?

**Next:** [2.3 — The Dot Product](03-the-dot-product.md)
