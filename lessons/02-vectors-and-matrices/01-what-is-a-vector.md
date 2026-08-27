# 2.1 — What Is a Vector

**One-sentence idea:** a vector is just a list of numbers describing one thing.

**Builds on:** [1.4 — Training vs. Inference](../01-ml-mindset/04-training-vs-inference.md)

## The picture

```
   House            sqft   bedrooms   age
   ┌──────┐          │        │        │
   │ 🏠   │  ──▶    [ 1500,     3,      15 ]   ◀── one vector, 3 numbers
   └──────┘                                        (always in this order)

   Any object     ──▶  pick properties  ──▶   a vector
   (email, song,        + a fixed order         (a point with that many
    customer, ...)                              numbers describing it)
```

## The everyday version

- Think of a house listing: 1500 sqft, 3 bedrooms, 15 years old.
- Written as a list, in a fixed order, that's `[1500, 3, 15]`.
- That list *is* a vector. Nothing more exotic than "some numbers, in an order everyone agrees on."

Any object can become a vector once you pick which properties to record and stick to that order:

- A house → `[sqft, bedrooms, age]`
- An email → `[word count, number of links, contains "free"?]`
- A song → `[tempo, duration, loudness]`

Every one of those is a point described by a fixed number of numbers. In ML, almost everything you feed into a model — an image, a sentence, a customer — first gets turned into a vector like this.

## Why "length" of the list matters

- The count of numbers in a vector is called its **dimension**.
- `[1500, 3, 15]` is a 3-dimensional vector — three numbers, three properties.
- A vector describing 50,000 different word counts in a document would be 50,000-dimensional.
- "Dimension" doesn't mean anything mystical here — it just means "how many numbers are in the list."

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| a vector | `x = [x₁, x₂, ..., xₙ]` | the ordered list itself |
| "x is a vector with n real numbers" | `x ∈ ℝⁿ` | `ℝ` = real numbers (ordinary decimals); `ℝⁿ` = a list of `n` of them |
| one specific entry | `xᵢ` | the value at position `i` (e.g. `x₂` is the 2nd entry) |

So the house vector is `x ∈ ℝ³`, and `x₂ = 3` (bedrooms) — the subscript is just "which position in the list." You'll see `x ∈ ℝⁿ` constantly in ML papers; it's saying nothing more than "x is a vector with n numbers in it."

**Check yourself:** If you describe a car by `[price, mileage, year, horsepower]`, what's the dimension of that vector? If two cars are described with the properties listed in a different order, can you compare their vectors directly?

**Next:** [2.2 — What Is a Matrix](02-what-is-a-matrix.md)
