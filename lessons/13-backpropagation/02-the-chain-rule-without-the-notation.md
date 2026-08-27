# 13.2 — The Chain Rule, Without the Notation

**One-sentence idea:** when one change causes another change causes another change, you find the total effect by multiplying each step's local effect together.

**Builds on:** [13.1 — Whose Fault Was the Error?](01-whose-fault-was-the-error.md)

## The picture

```
   oven temp  ──▶  cake wetness  ──▶  cake density  ──▶  taste score

   each arrow has its OWN local effect ("how much does the next
   thing change, per unit change in the thing before it"):

   +1°F temp   causes   -0.02  wetness      (a bit drier)
   +1 wetness  causes   -0.5   density       (wetter cake is fluffier, less dense)
   +1 density  causes   -3     taste score   (denser cake tastes worse)

   total effect of temp on taste = multiply the links together:

   (-0.02) × (-0.5) × (-3)  =  -0.03

   → turning the oven up slightly makes taste go DOWN, by about 0.03
     points of taste per degree — a small effect, but a real one,
     built entirely by chaining three small local effects
```

## The everyday version

- You almost never affect the thing you actually care about *directly*. You affect something, which affects something else, which finally affects the thing you care about.
- Turning up the oven doesn't touch "taste" directly — it changes moisture in the batter. That changed moisture changes how dense the baked cake ends up. That changed density is what finally changes how it tastes.
- Three links, three *local* effects — each one only describing what happens between two adjacent things in the chain, ignoring everything else.
- To find the *total* effect of the very first thing (oven temp) on the very last thing (taste), you don't need a brand-new calculation. You multiply the local effects along the chain, link by link.
- This works because each local effect is already answering "how much does output move, per unit of input" — which is exactly what a derivative measures ([3.1 — What a Derivative Means](../03-rate-of-change-and-gradients/01-what-a-derivative-means.md)). A chain of derivatives multiplies together into one overall derivative.

## Why multiplying (not adding) makes sense

- Suppose one link doubles its input's effect (a local factor of 2), and the next link cuts it in half again (a local factor of 0.5). Doubling then halving cancels out — the overall effect is ×1, unchanged.
- Multiplying captures that correctly: `2 × 0.5 = 1`. Adding would not: `2 + 0.5 = 2.5`, which is wrong.
- Each link's number is a *rate* ("how much for each unit"), and rates compose by multiplication — the same reason converting miles→feet→inches means multiplying three conversion factors together, not adding them.

## A second example, to see it's general

- A small change in ad spend changes number of clicks. A change in clicks changes number of signups. A change in signups changes revenue.
- Local effects: `+$1 spend → +0.4 clicks`, `+1 click → +0.1 signups`, `+1 signup → +$50 revenue`.
- Total effect of $1 more ad spend on revenue: `0.4 × 0.1 × 50 = $2`. Every extra ad dollar returns about $2 of revenue — found purely by chaining local rates, with no need to reason about spend and revenue directly at all.

## From words to math

The chain-rule pattern above, tied back to the derivative definition from [3.1](../03-rate-of-change-and-gradients/01-what-a-derivative-means.md):

| Plain English | Symbol |
|---|---|
| local effect of `g` on `f` | `df/dg` |
| local effect of `x` on `g` | `dg/dx` |
| total effect of `x` on `f`, through `g` | `df/dx` |

```
   df     df   dg
   ──  =  ── · ──
   dx     dg   dx

   "total effect  =  (local effect of the last link) × (local effect of the first link)"
```

Each factor (`df/dg`, `dg/dx`) is an ordinary derivative — the exact "nudge the input, measure the output" ratio from [3.1](../03-rate-of-change-and-gradients/01-what-a-derivative-means.md). The chain rule adds nothing new to what a derivative *means*; it just says that when a chain of variables sits between the input you're nudging and the output you're measuring, the total derivative is the product of each link's derivative. With more links (temp → wetness → density → taste has three), you just multiply more factors: `df/dx = df/dg₂ · dg₂/dg₁ · dg₁/dx`.

**Check yourself:** If link A→B has local effect `3` and link B→C has local effect `-2`, what is the total effect of A on C, and does increasing A increase or decrease C?

**Next:** [13.3 — Backprop: Passing Blame Backward](03-backprop-as-passing-blame-backward.md)
