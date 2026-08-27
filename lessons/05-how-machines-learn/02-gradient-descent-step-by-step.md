# 5.2 — Gradient Descent, Step by Step

**One-sentence idea:** watching a tiny model train, one weight and a handful of numbers, makes the training loop from the last lesson concrete instead of abstract.

**Builds on:** [5.1 — What Training Actually Does](01-what-training-actually-does.md)

## The picture — the weight climbing toward the answer

```
   weight
     5 ┤                                        ← target (guess would be exact)
       │                              ●  3.08
       │                    ●  2.6
       │          ●  2.0  (start)
     0 ┼──────────────────────────────────────▶ training round
                round 1   round 2   round 3

   loss
   900 ┤●
       │   ╲
   576 ┤    ●
       │      ╲
   369 ┤        ●
     0 ┼──────────────────────────────────────▶ training round
```

## A model with just one weight

Suppose you're predicting price from sqft alone, with no bias term: `guess = weight × sqft`. You have one training example: `sqft = 10`, `true price = 50`. Start with a random weight, say `weight = 2`.

**Round 1:**
```
guess = 2 × 10 = 20
loss  = (50 - 20)² = 900              ← very wrong, big loss
gradient (how loss changes per unit of weight) = -600   ← negative gradient means:
                                                            increasing the weight
                                                            decreases the loss
step_size = 0.001
new weight = 2 - 0.001 × (-600) = 2 + 0.6 = 2.6
```

**Round 2:**
```
guess = 2.6 × 10 = 26
loss  = (50 - 26)² = 576              ← smaller than 900 — improving
gradient = -480
new weight = 2.6 - 0.001 × (-480) = 2.6 + 0.48 = 3.08
```

**Round 3:**
```
guess = 3.08 × 10 = 30.8
loss  = (50 - 30.8)² = 368.64         ← still shrinking
```

## What to notice

- The weight climbs toward 5 (which would make `guess = 50`, matching the true price exactly).
- The loss shrinks a little more each round.
- This is [5.1](01-what-training-actually-does.md)'s four-step loop, made concrete with real numbers instead of a diagram.
- Real training does this same thing across millions of weights and examples at once — the mechanism per weight never changes.

## From words to math — where that `-600` actually comes from

The `-600` wasn't pulled from nowhere — it's `dL/dw` for `L = (y - wx)²`, worked out with the chain rule from [3.1](../03-rate-of-change-and-gradients/01-what-a-derivative-means.md):

```
dL/dw  =  2(y - wx) × (-x)  =  -2x(y - wx)
```

Plugging in round 1's numbers, `x=10`, `y=50`, `w=2`:

```
dL/dw  =  -2(10)(50 - 20)  =  -2(10)(30)  =  -600     ← exactly what was used above
```

Notice the gradient's size depends on the *current* error `(y - wx)`: a bigger miss produces a bigger-magnitude gradient — exactly why the steps shrink as training approaches the answer, not because `step_size` changes.

**Check yourself:** As the weight gets closer to 5, do you expect the gradient's size (not its sign) to get bigger or smaller? What does that mean for how big each step becomes as training progresses?

**Next:** [5.3 — Overfitting vs. Underfitting](03-overfitting-vs-underfitting.md)
