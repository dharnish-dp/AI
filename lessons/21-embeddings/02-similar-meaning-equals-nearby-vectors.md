# 21.2 — Similar Meaning Equals Nearby Vectors

**One-sentence idea:** words that mean similar things end up as points that sit close together in embedding space, and unrelated words end up far apart.

**Builds on:** [21.1 — Turning Words Into Vectors](01-turning-words-into-vectors.md)

## The picture

```
   a 2D slice of embedding space (real embeddings have hundreds of dimensions —
   imagine this flattened down to 2 just so it fits on a page)

        │
        │        king ●
        │           ●  queen
        │        prince ●
        │
        │
        │
        │                                    ● car
        │                                        ● banana
        └──────────────────────────────────────────────▶

   royalty words cluster tightly together
   car and banana sit far from royalty AND far from each other
   (they're unrelated to royalty and to each other)
```

## The everyday version

- Imagine a map of a city where houses aren't placed by address, but by "how alike are these neighborhoods" — expensive suburbs cluster on one side, college dorms cluster on another, and the two clusters sit far apart on the map.
- Embedding space works the same way, except the "map" has hundreds of directions instead of 2, and the things being placed are words instead of houses.
- Words that show up in similar situations — `king`, `queen`, `prince` — get pulled toward the same neighborhood of that space. Words with nothing in common — `car`, `banana` — land far from that neighborhood, and far from each other too.
- This is the entire payoff of turning words into vectors at all: distance in the space becomes a stand-in for closeness in meaning.

## Measuring "close"

- "Close" needs a number, and the tool for that is the dot product from [2.3 — The Dot Product](../02-vectors-and-matrices/03-the-dot-product.md).
- In practice, embeddings are compared with a slightly adjusted version of the dot product called **cosine similarity** — it asks "do these two vectors point in the same *direction*," ignoring how long each vector happens to be.
- A cosine similarity near `1` means "point almost the same way" (very similar meaning). Near `0` means "unrelated." Near `-1` means "opposite."

```
   cosine_similarity(king, queen)  ≈  0.75   (both royalty — high)
   cosine_similarity(king, car)    ≈  0.05   (unrelated — near zero)
```

## Why this property is the whole point

- Once "similar meaning → nearby vectors" holds, a huge pile of tasks become simple geometry:
  - **Search:** find documents whose vector is close to the query's vector.
  - **Grouping:** cluster nearby vectors to find topics no one labeled by hand.
  - **Analogy:** the classic `king − man + woman ≈ queen` works because the *direction* from `man` to `woman` is roughly the same as the direction from `king` to `queen` — royalty and gender end up as roughly separable directions in the space, purely as a byproduct of training.
- None of this was programmed in explicitly. It falls out of the training process covered in the next lesson.

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| two word vectors | `a, b ∈ ℝᵃ` | same shape, same table from [21.1](01-turning-words-into-vectors.md) |
| raw dot product | `a · b` | bigger when both vectors point the same way and are long |
| length of a vector | `\|a\|` | how far the point is from the origin |
| cosine similarity | `cos(θ) = (a · b) / (\|a\|\|b\|)` | the dot product, with length divided out — leaves only "same direction or not" |

Dividing by both lengths is what makes cosine similarity fair: a word mentioned constantly in training data can end up with a longer vector than a rare word, and cosine similarity refuses to let that raw length matter — only *direction* (meaning) counts.

**Check yourself:** Two word vectors have a cosine similarity of `0.02`. Are these words likely to be synonyms, unrelated, or opposites?

**Next:** [21.3 — How Embeddings Get Learned](03-how-embeddings-get-learned.md)
