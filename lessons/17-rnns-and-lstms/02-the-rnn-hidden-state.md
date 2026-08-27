# 17.2 — The RNN Hidden State

**One-sentence idea:** an RNN reads a sequence one step at a time and, at every step, updates a running summary — the hidden state — by blending the new input with everything it had summarized so far.

**Builds on:** [17.1 — Why Sequences Need Memory](01-why-sequences-need-memory.md)

## The picture

```
   TIME →          t=1                t=2                t=3

                  ┌──────┐           ┌──────┐           ┌──────┐
   x1 = "the" ──▶ │      │           │      │           │      │
                  │ RNN  │──▶ h1 ──▶ │ RNN  │──▶ h2 ──▶ │ RNN  │──▶ h3
   h0 (blank) ──▶ │ step │   x2="cat"│ step │   x3="sat"│ step │
                  └──────┘  ──▶─┘    └──────┘  ──▶─┘    └──────┘
                                                             │
                                                             ▼
                                                       final summary,
                                                       used for prediction

   SAME weights (same little "RNN step" box) reused at every position.
   h_t = "everything the network has gathered from x1 ... xt, so far"
```

## The everyday version

- Imagine reading a sentence and, after every word, updating a one-sentence mental summary of "what this is about so far" — you don't re-read from scratch each time, you just fold the new word into your existing summary.
- Read "the" → summary: "some noun phrase is starting."
- Read "cat" → summary updates to: "this is about a cat."
- Read "sat" → summary updates to: "a cat is doing something — sitting."
- That running summary is the **hidden state**. It's a fixed-size list of numbers (not English text, in a real network) that gets **overwritten** at every step by combining the old summary with the new word.
- Crucially, the *rule* for updating the summary — "look at the new word and the old summary, produce a new summary" — is the same rule at every step. That's the "same weights reused" idea from [17.1](01-why-sequences-need-memory.md): one small step, applied again and again.

## Updating the summary, step by step

- At each time step `t`, the RNN has two things available: the current input `xt` and the previous hidden state `h_{t-1}` (the summary carried in from the last step).
- It combines them — a weighted mix of both, the same weight-and-sum idea from [6.1](../06-linear-and-logistic-regression/01-what-a-weight-is.md) — and squashes the result through a nonlinearity (an activation function, [12.3](../12-neural-networks-from-scratch/03-why-you-need-an-activation-function.md)) to get the new hidden state `ht`.
- `h0`, the very first hidden state before any input has been seen, usually starts as all zeros — "no summary yet."
- After the last time step, `hn` (the final hidden state) holds a summary of the *entire* sequence, and that's typically what gets handed to the rest of the network to make a prediction — "positive review" or "negative review," for example.

## From words to math

```
   plain-English step                    symbol                meaning
   ─────────────────────────────────────────────────────────────────────────
   "new input right now"           →     x_t              current word/element
   "summary carried in"            →     h_(t-1)           previous hidden state
   "mix them with weights"         →     Wx·x_t + Wh·h_(t-1) + b
   "squash to keep numbers sane"   →     tanh( ... )        activation, Module 12
   "the new summary"               →     h_t
```

```
h_t = tanh( Wx·x_t + Wh·h_(t-1) + b )
```

`Wx` decides how much the *new* input matters, `Wh` decides how much of the *old* summary to carry forward, `b` is the usual bias ([6.1](../06-linear-and-logistic-regression/01-what-a-weight-is.md)) — and the same `Wx`, `Wh`, `b` are reused unchanged at every single time step, no matter how long the sequence is.

**Check yourself:** If `h_(t-1)` already captures "the sentence so far is about a cat," and `x_t` is the word "meowed," what should the updated `h_t` roughly capture?

**Next:** [17.3 — The Vanishing Gradient Problem](03-the-vanishing-gradient-problem.md)
