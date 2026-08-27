# 4.3 — Distributions

**One-sentence idea:** a distribution is just a shape describing how likely each possible outcome is.

**Builds on:** [4.2 — Mean and Variance](02-mean-and-variance.md)

## The picture

```
   Height distribution (Gaussian / "normal")

                    ___
                  /     \        ← narrow σ²: tall, narrow hump
                /         \
         ______/           \______
        4'6"    5'6" (μ)    6'6"

        small σ² = narrow, tall hump         large σ² = wide, flat hump
             ▁▂▅█▅▂▁                            ▁▁▂▃▄▄▃▂▁▁
```

## The everyday version

- Think of human height. Almost nobody is 3 feet or 8 feet tall — most people cluster around an average, with fewer and fewer people the further you get from it in either direction.
- Plot every person's height as a bar and you get a hump shape: tall in the middle, tapering off at both ends. That hump is a **distribution** — for every possible value, roughly how common it is.
- This particular hump has a name — the **Gaussian** (or "normal") distribution. It shows up constantly because it's what naturally happens when many small, independent effects (genetics, nutrition, environment) add up together.
- It's fully described by just two numbers from the last lesson: the mean `μ` (where the hump is centered) and the variance `σ²` (how wide the hump is).

## Not every distribution is a hump

- A coin flip has only two outcomes, each equally likely — a flat, two-value distribution, not a hump.
- A classifier choosing between "cat," "dog," and "bird" outputs a distribution too: a probability for each of the three, all adding up to 1, no bell-curve shape required.
- The common thread across all distributions, hump-shaped or not, is the one rule from [4.1](01-what-probability-measures.md): every possible outcome gets a number between 0 and 1, and they all add up to exactly 1.

## From words to math

The Gaussian's hump shape is produced by one formula, built entirely from `μ` and `σ²`:

```
              1                    (x - μ)²
f(x)  =  ──────────── × exp( -  ───────────── )
          √(2πσ²)                    2σ²
```

You don't need to evaluate this by hand, but it's worth seeing *why* it has that shape:

- `(x - μ)²` is a squared distance from the mean — always positive, growing fast as `x` moves away from `μ`.
- The `-` in front of it means the exponent gets *more negative* the further `x` strays — and `exp(very negative number)` is *tiny*. That's the tapering-off tails.
- `σ²` in the denominator controls how fast it tapers: small `σ²` makes the exponent swing very negative for even a small distance (narrow, tall hump); large `σ²` lets `x` wander further before the exponent responds (wide, flat hump) — exactly the two shapes in the picture above.

**Check yourself:** Does a fair six-sided die's distribution look like a hump, or is every outcome equally likely?

**Next:** [4.4 — What a Loss Function Measures](04-what-a-loss-function-measures.md)
