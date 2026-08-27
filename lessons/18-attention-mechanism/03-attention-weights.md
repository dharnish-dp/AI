# 18.3 — Attention Weights

**One-sentence idea:** softmax turns the raw relevance scores from the query-key comparison into a proper probability distribution — non-negative numbers that sum to exactly 1 — so "how much to focus on each position" is well-defined.

**Builds on:** [18.2 — Query, Key, Value](02-query-key-value.md)

## The picture

```
   raw scores (dot products, can be any size, even negative)

   score("it", The)     =  0.0
   score("it", animal)  =  2.0     ← highest — Q_it and K_animal point the same way
   score("it", it)      =  0.2

   these are NOT usable as "how much to focus on each" yet:
   they don't sum to 1, and a negative score would mean negative focus — meaningless

              │
              ▼  softmax: exponentiate, then normalize
              │
   exp:      [1.00,  7.39,  1.22]         (e^0.0, e^2.0, e^0.2)
   sum  =     9.61
   weights:  [0.10,  0.77,  0.13]         ← NOW these sum to exactly 1.0

              │
              ▼  use weights to blend the Values
              │
   output("it") = 0.10×V_The + 0.77×V_animal + 0.13×V_it
                                 ↑
                    "it" now mostly carries "animal"'s information
```

## The everyday version

- Recall from [4.1 — What Probability Measures](../04-probability-and-statistics/01-what-probability-measures.md): a probability is a number between 0 and 1, and all the probabilities of the different ways something can go must add up to exactly 1.
- Raw dot-product scores don't obey either rule — they can be negative, and three scores like `0.0, 2.0, 0.2` don't add up to 1 no matter how you look at them.
- Softmax is the fix: it's a rule for converting *any* list of numbers into a valid probability distribution over those same options, while still preserving which ones were biggest.
- You already met a one-option version of this idea. [6.3 — Logistic Regression](../06-linear-and-logistic-regression/03-logistic-regression.md) used the sigmoid function to squeeze one raw score into a single probability between 0 and 1 (yes/no, spam/not-spam). Softmax is what you reach for the moment there are more than two options to choose between — squeeze a whole list of raw scores into a whole list of probabilities that sum to 1, one probability per position being attended to.

## How softmax does it

- **Step 1 — make everything positive.** Raise `e` (Euler's number, ≈2.718) to the power of each score. Since `eˣ` is always positive no matter what `x` is, this instantly removes the "negative score" problem, while still keeping bigger scores mapped to bigger results.
- **Step 2 — normalize.** Divide each of those positive numbers by the total sum of all of them. Now every number is between 0 and 1, and they all add up to exactly 1 — a valid probability distribution.
- The position with the highest raw score ends up with the highest weight, but every position still gets *some* nonzero weight — softmax is a "soft" winner-take-most, not a hard "pick exactly one and ignore the rest."

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| raw relevance score, query i vs. key j | `sᵢⱼ` | from the dot product in [18.2](02-query-key-value.md) |
| exponentiate (always positive) | `e^{sᵢⱼ}` | ranks the same as `sᵢⱼ` but never negative |
| normalize by the total | `÷ Σₖ e^{sᵢₖ}` | forces everything to sum to 1 |
| the attention weight | `αᵢⱼ` | final "how much position i focuses on position j" |

```
              e^{sᵢⱼ}
αᵢⱼ  =   ─────────────         ← softmax, applied across all j for a fixed i
           Σₖ e^{sᵢₖ}

check:      Σⱼ αᵢⱼ  =  1        ← every row of attention weights is a valid
                                   probability distribution, exactly like
                                   P(rain) + P(no rain) = 1 in 4.1
```

Once you have `αᵢⱼ` for every key j, the final output for position i is the weighted blend of every Value introduced in [18.2](02-query-key-value.md):

```
output_i  =  Σⱼ αᵢⱼ · Vⱼ
```

That's the full mechanism, start to finish: a query dotted against every key gives raw scores, softmax turns those scores into weights that sum to 1, and the weights blend the values into one output vector per position.

**Check yourself:** Raw scores for a query against three keys are `1.0, 1.0, 1.0` (all tied). Without computing anything, what should the three softmax weights be, and why does that make sense given they were all equally relevant?

**Module 18 complete. Continue to Module 19 — Transformers (see [00-course-map.md](../00-course-map.md); not yet rewritten in this format).**
