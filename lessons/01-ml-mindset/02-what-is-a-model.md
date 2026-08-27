# 1.2 — What Is a Model

**One-sentence idea:** a model is just a function with knobs on it, and "learning" means turning those knobs until the function's guesses stop being wrong.

**Builds on:** [1.1 — Programming vs. ML](01-programming-vs-ml.md)

## The picture

```
                     ┌─────────────────────────┐
   input   ────▶     │   f( · ; knobs)         │   ────▶   output
   (x)               │                         │           (ŷ, "the guess")
                     │   knobs = w, b          │
                     │   ("weights", "bias")   │
                     └─────────────────────────┘
                              ▲
                              │  training turns these
                              │  until guesses stop
                              │  being wrong
```

Same radio-dial idea, in a box: numbers go in on the left, the box does a fixed calculation using its current knob settings, and a number (or category) comes out on the right.

## The everyday version

- Think of an old radio with a tuning dial. Turn the dial, and the station changes. The dial is a *knob*; the station you hear is the *output*.
- A model is the same idea, scaled up. It's a function that takes an input (a house's size, a photo, an email) and produces an output (a price, "cat" or "not cat", "spam" or "not spam").
- Inside the function are knobs — usually a lot of them, sometimes millions. Each knob is called a **weight**, because it controls how much one piece of information matters to the final answer.
- A brand-new, untrained model has its knobs at random, meaningless positions — a radio dial parked between two stations, playing static.
- Training turns those knobs, a little at a time, until the static clears and the model reliably lands on the right answer.

## Where "learning" actually happens

- Nothing about the *shape* of the model changes during training — the function stays the function.
- What changes is only the position of the knobs. That's it.
- Every model in this course — a straight line, a tree, a neural network with a billion parameters — is "trained" by the same idea: try an input, see how wrong the output was, turn the knobs a bit to make it less wrong, repeat thousands of times.

## From words to math

Put a label on every part of the picture above, and you get the notation every paper and library uses:

| Plain English | Symbol | Meaning |
|---|---|---|
| the input | `x` | the house's size, the photo, the email |
| the collection of all the knobs | `θ` (theta) | every weight, bundled into one object |
| the fixed shape of the function | `f` | "straight line," "tree," "neural network," ... |
| the model's guess | `ŷ` ("y-hat") | what the function outputs |
| the true answer | `y` | what the guess is trying to match |

Put together: **`ŷ = f(x; θ)`** — "the guess equals `f` of `x`, using knob settings `θ`." The semicolon is doing real work: it separates the input (`x`, changes every time you use the model) from the knobs (`θ`, fixed once training finishes).

Training itself is a search: `θ* = argmin_θ L(θ)` — "the best knob setting `θ*` is whichever `θ` makes the loss `L(θ)` as small as possible." `argmin` reads as "the input that produces the smallest output" (not the smallest output itself) — `θ*` is a *setting of the knobs*, not a number.

**Check yourself:** If two people train the exact same model on the exact same data, but one starts the knobs at a different random position, could they end up with different final knob settings? (Yes — and that's normal. There isn't one single "correct" set of knobs, just settings that make the model's guesses good enough.)

**Next:** [1.3 — Types of Learning](03-types-of-learning.md)
