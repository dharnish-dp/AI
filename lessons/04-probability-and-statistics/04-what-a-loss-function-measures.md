# 4.4 — What a Loss Function Measures

**One-sentence idea:** a loss function turns "how wrong was the model's guess" into a single number that gradient descent can try to shrink.

**Builds on:** [4.3 — Distributions](03-distributions.md)

## The picture

```
   dartboard analogy:

        🎯                        the FARTHER the dart lands
       ╱│╲                        from the bullseye, the
      ╱ │ ╲                       bigger the "loss" for that throw
     ╱  │  ╲
        │
      (true price)
        │
        ●  ← guess landed here — measure the distance, square it
```

## The everyday version

- Imagine a dart player scoring themselves not by "hit or miss" but by how far each dart landed from the bullseye. That distance — one number per throw — is a way of measuring wrongness you can compare across throws and try to minimize.
- A loss function does exactly this for a model's predictions: look at the guess and the true answer, produce one number — bigger means more wrong, smaller (ideally zero) means correct.
- Recall from [1.2](../01-ml-mindset/02-what-is-a-model.md) that training means turning weights to reduce wrongness — the loss is the precise definition of "wrongness" training is trying to shrink.

```
true price = 320,000
guess      = 300,000
loss (squared error) = (320,000 - 300,000)² = 400,000,000

The bigger the miss, the bigger the loss — and squaring it punishes
big misses much more harshly than small ones.
```

## Different tasks need different losses

Predicting a number (a price) and predicting a category (spam or not) are wrong in different ways, so they use different loss functions — but both boil down to the same idea: one number that's small when the model is right and large when it's badly wrong. This is also the number whose gradient, from [3.3](../03-rate-of-change-and-gradients/03-the-gradient.md), tells the model which direction to nudge every weight.

## From words to math

**For predicting a number — mean squared error (MSE):**

```
         1
L  =    ─── Σᵢ (yᵢ - ŷᵢ)²
         n
```

Average, over every training example, of the squared miss above. It's not arbitrary — it's the same squared-distance-from-center shape as the variance formula from [4.2](02-mean-and-variance.md), and it falls directly out of assuming prediction errors are Gaussian-distributed noise around the truth, from [4.3](03-distributions.md).

**For predicting a category — cross-entropy:**

```
L  =  -Σᵢ yᵢ log(ŷᵢ)
```

| Situation | What happens |
|---|---|
| `ŷᵢ` near 1 (correct, confident) | `log(ŷᵢ)` near 0 → tiny loss |
| `ŷᵢ` near 0 (wrong, confident) | `log(ŷᵢ)` swings sharply negative → the leading `-` turns it into a **large positive loss** |

Where `yᵢ` is 1 for the true class and 0 otherwise, and `ŷᵢ` is the model's predicted probability for that class. Being confidently wrong is punished hard — being correctly confident costs almost nothing.

**Check yourself:** Why does squaring the error (instead of just using the raw difference) make a loss function punish a guess that's off by 100 much more than four guesses that are each off by 25?

**Next:** Module 4 complete. Continue to Module 5 — How Machines Learn (see [00-course-map.md](../00-course-map.md); not yet rewritten in this format).
