# 4.1 — What Probability Measures

**One-sentence idea:** probability is just a number between 0 and 1 that says how likely something is, with 0 meaning "never" and 1 meaning "always."

**Builds on:** [3.4 — Gradient Descent](../03-rate-of-change-and-gradients/04-gradient-descent.md)

## The picture

```
   0.0 ─────────────────────── 0.5 ─────────────────────── 1.0
   never              less likely  |  more likely            always
                                50/50

   P(rain) = 0.7 ──────────────────────────●──────────
   P(no rain) = 1 - 0.7 = 0.3 ──────●
                                    (the two always add up to exactly 1)
```

## The everyday version

- Think about a weather forecast that says "70% chance of rain." That single number, 0.7, summarizes uncertainty into one comparable scale: closer to 1 means more likely, closer to 0 means less likely, 0.5 means a complete toss-up.

```
P(rain) = 0.7   → 70% likely
P(no rain) = 1 - 0.7 = 0.3   → the two possibilities always add up to 1
```

That's the whole foundation: every probability lives between 0 and 1, and the probabilities of all the ways something could turn out always add up to exactly 1.

## Conditional probability — likelihood given extra information

- Weather forecasts change once you know more. "70% chance of rain today" might become "90% chance of rain, *given that* dark clouds just rolled in."
- Writing "given that" as `|`: `P(rain | dark clouds) = 0.9`.
- Same idea used constantly in ML: `P(spam | contains "FREE MONEY")` is much higher than `P(spam)` on its own, because that extra piece of information shifts how likely spam becomes.

## From words to math

`P(rain | clouds)` and `P(clouds | rain)` sound similar but ask different questions — and they're rarely equal:

```
"how likely is rain,           "how likely are clouds,
 given clouds?"                 given rain?"

 P(rain | clouds)      ≠        P(clouds | rain)
```

**Bayes' theorem** converts between the two:

```
              P(B | A) × P(A)
P(A | B)  =  ─────────────────
                   P(B)
```

It's useful precisely because one direction is often much easier to know than the other. You might easily know `P(contains "FREE MONEY" | spam)` from simply counting past spam emails — and use Bayes' theorem to flip it around into the thing you actually want: `P(spam | contains "FREE MONEY")`.

**Check yourself:** If `P(spam) = 0.03` overall, but `P(spam | contains "FREE MONEY") = 0.92`, what does that tell you about how strong a clue that phrase is?

**Next:** [4.2 — Mean and Variance](02-mean-and-variance.md)
