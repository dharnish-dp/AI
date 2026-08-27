# 15.2 — L1 and L2 Penalties

**One-sentence idea:** you can discourage a model from using unnecessarily large weights by adding a penalty for weight size directly into the loss it's trying to minimize.

**Builds on:** [15.1 — Why Bigger Models Overfit More](01-why-bigger-models-overfit-more.md)

## The picture

```
   ordinary loss                    regularized loss
   ──────────────                   ──────────────────────────────
   "how wrong are                   "how wrong are my predictions"
    my predictions"                        +
                                     "how large are my weights"

   L(w)  =  loss_on_data(w)         L(w)  =  loss_on_data(w)  +  λ · penalty(w)

                                     ↑ the same training loop from
                                       14.1 now has one extra term
                                       pulling every weight toward zero
```

## The everyday version

- Left alone, a model has no reason to prefer small weights over large ones — it only cares about fitting the training data as closely as possible, which is exactly the overfitting risk from [15.1](01-why-bigger-models-overfit-more.md).
- A penalty term is a built-in "tax" on weight size: every weight the model wants to grow costs it something, so it only grows a weight when the fit improves enough to be worth the tax.
- Think of it like a company with a fixed budget for hiring: adding one more employee (one more large weight) has to be justified by real value added, or it isn't worth the cost. Left unconstrained, the company would over-hire — take on staff whose only real contribution is fitting an unusual one-off situation.
- `λ` (lambda) is the tax rate. `λ = 0` means no regularization at all — back to plain overfitting risk. A very large `λ` taxes weights so heavily the model is forced toward the trivial, always-near-zero prediction — underfitting.

## Two ways to tax weight size — L2 and L1

- **L2 penalty ("ridge"):** taxes the *square* of each weight. Squaring, the same operation from [4.2 — Mean and Variance](../04-probability-and-statistics/02-mean-and-variance.md), punishes big weights much harder than small ones — a weight of 10 contributes 100 to the penalty, a weight of 1 only contributes 1. Result: L2 shrinks every weight a little, smoothly, but rarely forces any weight all the way to exactly zero.
- **L1 penalty ("lasso"):** taxes the *absolute value* of each weight, regardless of size. A weight of 10 costs 10 in tax; a weight of 1 costs 1 — the tax scales evenly, not quadratically. Because the tax doesn't shrink to nothing as the weight shrinks, L1 keeps pushing a small, marginally-useful weight all the way down to exactly zero — effectively deleting that feature from the model.
- This is why L1 is used for **automatic feature selection** (it tells you which features the model considered worth keeping at all) while L2 is used as a general-purpose "keep every weight modest" shrinkage.

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| tax on weight size, squared | `L2 penalty = Σᵢ wᵢ²` | sum of every weight, squared |
| tax on weight size, absolute value | `L1 penalty = Σᵢ \|wᵢ\|` | sum of every weight's magnitude |
| how heavily the tax is applied | `λ` | a chosen constant; `λ = 0` disables the penalty |
| the actual training objective | `L(w) = loss_on_data(w) + λ · penalty(w)` | this is what gradient descent (from [14.1](../14-optimization/01-gradient-descent-at-neural-network-scale.md)) actually minimizes |

```
   L2:  L(w)  =  loss_on_data(w)  +  λ Σᵢ wᵢ²        → shrinks all weights smoothly
   L1:  L(w)  =  loss_on_data(w)  +  λ Σᵢ |wᵢ|       → drives some weights to exactly 0
```

**Check yourself:** Two candidate weights are being penalized: one weight is `0.01` and another is `10.0`. Under an L2 penalty, roughly how much more costly is the large weight than the small one? Under L1, how much more costly is it?

**Next:** [15.3 — Dropout](03-dropout.md)
