# 3.3 — The Gradient

**One-sentence idea:** the gradient is just a derivative computed separately for every single weight, packed into one vector.

**Builds on:** [3.2 — Slope Tells You Which Way to Go](02-slope-tells-you-which-way-to-go.md)

## The picture

```
   A REAL hillside has slope in more than one direction:

                    north-south slope: ∂L/∂w1
                              │
                              ▼
              ┌───────────────────────────┐
        west  │                           │  east
   (∂L/∂w2)   │      you are here         │
              │                           │
              └───────────────────────────┘

   Feel BOTH slopes separately, then bundle them into
   one vector — that bundle points the true downhill direction.

              gradient = [ ∂L/∂w1, ∂L/∂w2, ∂L/∂w3, ... ]
                            ▲        ▲        ▲
                       one derivative per weight,
                      everything else held frozen
```

## The everyday version

- Go back to the foggy hillside. So far you've imagined only one direction to step in — but a real hillside lets you step north-south *and* east-west, and the ground might slope differently along each.
- To know the *true* downhill direction, you'd feel the slope along each direction separately, then combine them.
- A model with many weights is like standing on a hillside with one "direction" per weight — sometimes millions of them.
- The **gradient** is the list of "how does the loss change if I nudge this one weight, holding everything else fixed" — one such number per weight, then bundled into a single vector using exactly the idea from [2.1 — What Is a Vector](../02-vectors-and-matrices/01-what-is-a-vector.md).

Each entry is an ordinary derivative like the ones from the last two lessons — just one derivative per weight, treating all the other weights as if they were momentarily frozen.

## Why it's a vector, not just a list of separate numbers

Bundling them into one vector matters because it tells you the full downhill direction across *all* the weights at once — the same way knowing both the north-south slope and the east-west slope tells you the true downhill direction on the hillside, not just two separate, disconnected facts.

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| "how loss changes from wᵢ alone, others frozen" | `∂L/∂wᵢ` | a **partial** derivative — the curly `∂` (instead of plain `d`) signals `L` depends on more than one variable |
| all of them, bundled into one vector | `∇L(θ)` | "nabla" or "del" — take `∂L/∂(each entry of θ)`, stack the results |

```
∇L(θ)  =  [ ∂L/∂w1,  ∂L/∂w2,  ∂L/∂w3,  ... ]
```

That's it — `∇L(θ)` is exactly the hillside picture above, written as one symbol instead of a sentence.

**Check yourself:** If a model has 5 weights, how many numbers are in its gradient?

**Next:** [3.4 — Gradient Descent](04-gradient-descent.md)
