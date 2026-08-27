# 18.2 — Query, Key, Value

**One-sentence idea:** attention works like a lookup — a "query" (what am I looking for) is compared against every "key" (a label describing each piece of information) to get a relevance score, and those scores decide how much of each "value" (the actual content) to blend together.

**Builds on:** [18.1 — Why Attention Was Invented](01-why-attention-was-invented.md)

## The picture

```
   library card catalog, but every card is checked at once

   QUERY: "books about deep-sea creatures"
                    │
                    │  compare against every card's KEY (its subject label)
                    ▼
   ┌────────────────────────────────────────────────────────┐
   │ KEY: "deep-sea biology"     → high match  → weight 0.7 │
   │ KEY: "space exploration"    → low match   → weight 0.05│
   │ KEY: "marine ecosystems"    → medium match → weight 0.2│
   │ KEY: "medieval history"     → no match    → weight 0.05│
   └────────────────────────────────────────────────────────┘
                    │
                    │  use weights to blend the VALUES (actual book content)
                    ▼
   result = 0.7×(deep-sea book) + 0.2×(marine book) + 0.05×(space) + 0.05×(history)

   → mostly deep-sea content, a little marine-ecosystem content,
     almost nothing from the irrelevant cards
```

## The everyday version

- Imagine searching a library's card catalog by hand.
- You show up with a **question** in mind — "I want books about deep-sea creatures." That question is the **query**.
- Every card in the catalog has a **subject label** written on it — "deep-sea biology," "space exploration," and so on. That label is the **key**. It's not the book itself, just a tag describing what the book is about.
- You compare your query against every card's key and judge how well they match. Cards with a strongly matching label get more of your attention; cards with an unrelated label get ignored.
- Once you know which cards matter, you go pull the **actual books** off the shelf — that's the **value**, the real content you take away with you.
- Attention does this exact three-step process, for every word in a sentence, all at once, and it does it with numbers instead of a human skimming labels.

- **Query (Q):** what this position is looking for right now.
- **Key (K):** a label every position advertises about what it contains.
- **Value (V):** the actual content that position will hand over if it gets picked.
- The trick that makes this work in a neural network: Q, K, and V are not hand-written labels — they are all learned. The model looks at each word's embedding and learns three different projections of it: one version suited for "asking" (query), one suited for "advertising" (key), and one suited for "delivering" (value).

## Turning a match into a number

- "How well does a query match a key" needs to become a single number — a relevance score — for every pair.
- The dot product from [2.3 — The Dot Product](../02-vectors-and-matrices/03-the-dot-product.md) does exactly this: it takes two vectors and returns one number that's large when they point in a similar direction, and small (or negative) when they don't.
- So the query for "it" and the key for "animal" — if the model has learned to align them — produce a large dot product. The query for "it" and the key for "street" produce a small one.
- This is the same mechanism as the "diving judges" analogy in 2.3 — multiply matching pieces, add them up — just applied here to "how relevant is this key to this query" instead of "how much does this feature count."

```
score("it" asks, "animal" offers)  =  Q_it · K_animal    ← one dot product, one number
score("it" asks, "street" offers)  =  Q_it · K_street     ← another dot product, another number
```

Every position produces one score against every other position — that full grid of scores is what the next lesson turns into proper attention weights.

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| "what am I looking for" | `Q` (query) | a vector, one per position, learned from that position's embedding |
| "what do I advertise that I contain" | `K` (key) | a vector, one per position, learned from that position's embedding |
| "what I actually hand over if chosen" | `V` (value) | a vector, one per position, learned from that position's embedding |
| "how relevant is key j to query i" | `Qᵢ · Kⱼ` | one number — the dot product from [2.3](../02-vectors-and-matrices/03-the-dot-product.md) |
| "the result for position i" | `Σⱼ (weightᵢⱼ) Vⱼ` | a blend of every value, weighted by relevance |

```
raw score for query i against key j:   sᵢⱼ  =  Qᵢ · Kⱼ
```

That's the entire lookup, in one line: compare, score, and — once those scores are turned into proper weights (next lesson) — blend the values accordingly.

**Check yourself:** In the library analogy, which part plays the role of the query, which plays the role of the key, and which plays the role of the value — and why is the key not the same thing as the value?

**Next:** [18.3 — Attention Weights](03-attention-weights.md)
