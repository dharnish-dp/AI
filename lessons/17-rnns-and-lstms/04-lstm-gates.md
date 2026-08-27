# 17.4 — LSTM Gates

**One-sentence idea:** an LSTM fixes the vanishing gradient problem by giving the network explicit "forget," "input," and "output" gates so it can deliberately choose what to keep, add, or expose at each step, instead of blindly squashing everything through `tanh` every time.

**Builds on:** [17.3 — The Vanishing Gradient Problem](03-the-vanishing-gradient-problem.md)

## The picture

```
   PLAIN RNN — one path, always fully squashed and multiplied through

   h_(t-1) ──▶ [ mix + squash ] ──▶ h_t     ← no choice, every step reshapes everything

   LSTM — a protected "cell state" running alongside, gated on/off deliberately

                         forget gate        input gate
                              │                  │
                              ▼                  ▼
   c_(t-1) ───────────────▶ (×) ───────────▶ (+) ───────────▶ c_t
                                                ▲
                                          new candidate info
                                                │
                                         output gate decides
                                         how much of c_t leaks
                                         into the visible h_t
                                                ▼
                                               h_t

   forget gate ≈ 1  →  cell state passes through almost untouched
   forget gate ≈ 0  →  old information is deliberately dropped
```

## The everyday version

- A plain RNN is like a whiteboard that gets completely wiped and rewritten at every single step — no way to protect anything you wrote earlier, so old information fades a little more each time ([17.3](03-the-vanishing-gradient-problem.md)).
- An LSTM is like keeping a **separate notebook** (the cell state) next to the whiteboard, with three deliberate decisions made at every step:
  - **Forget gate:** "Of what's already in the notebook, how much should I cross out?"
  - **Input gate:** "Of the new information I just read, how much is worth writing in?"
  - **Output gate:** "Of everything in the notebook, how much should I actually reveal right now?"
- Each gate is a number between 0 and 1 for every slot in the notebook — 0 means "block it completely," 1 means "let it through completely." The network *learns* how to set these gates from data, rather than the amount of forgetting being a fixed, unavoidable side effect of squashing through `tanh`.
- The key fix: when the forget gate is close to 1, the cell state passes from one step to the next with almost no shrinkage — no repeated multiplication by a small number, no vanishing. Information can now survive dozens or hundreds of steps if the network has learned that it's worth keeping.

## Why this actually solves the vanishing problem

- Recall from [17.3](03-the-vanishing-gradient-problem.md): the vanishing problem comes from multiplying many numbers less than 1 together across time steps.
- The LSTM's cell state still gets multiplied by the forget gate at every step — but the forget gate isn't stuck near some fixed shrinking value. It's a learned, per-step decision, and for information the network has learned matters, it can push that gate near 1 and let the signal (and its gradient) flow through almost unchanged — informally called a **gradient highway**.
- This doesn't make an LSTM immune to all training difficulty, but it gives the network a *mechanism* to preserve long-range information on purpose, where a plain RNN had no such mechanism at all.

## From words to math

| plain English | symbol | meaning |
|---|---|---|
| "how much old cell state to keep" | `f_t = σ(...)` | forget gate, one number per slot in `(0,1)` |
| "how much new info to add" | `i_t = σ(...)` | input gate, in `(0,1)` |
| "what the new info actually is" | `c̃_t = tanh(...)` | candidate content to possibly add |
| "update the protected memory" | `c_t = f_t ⊙ c_(t-1) + i_t ⊙ c̃_t` | keep some old + add some new |
| "how much of memory to expose" | `o_t = σ(...)`, then `h_t = o_t ⊙ tanh(c_t)` | output gate filters memory into the visible hidden state |

`σ` (sigmoid, from [6.3](../06-linear-and-logistic-regression/03-logistic-regression.md)) squashes each gate into `(0,1)`, so it behaves like a dial rather than an on/off switch. `⊙` means multiply element by element, one gate value per memory slot, not one gate for the whole vector.

**Check yourself:** If the forget gate for a particular slot in the cell state is learned to be very close to 1 for many time steps in a row, what happens to information stored in that slot, and why does that help with the vanishing gradient problem from the previous lesson?

**Next:** Module 17 complete. Continue to Module 18 — Attention Mechanism (see [00-course-map.md](../00-course-map.md); not yet rewritten in this format).
