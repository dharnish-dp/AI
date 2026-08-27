# 17.3 — The Vanishing Gradient Problem

**One-sentence idea:** to learn from something that happened many steps ago, an RNN's gradient has to pass back through every step in between, and multiplying that many small numbers together shrinks the signal toward zero.

**Builds on:** [17.2 — The RNN Hidden State](02-the-rnn-hidden-state.md)

## The picture

```
   BACKPROPAGATION THROUGH TIME — the chain rule, applied across every step

   error at the end
        │
        ▼
   ∂L/∂h_n ──▶ ×(small) ──▶ ×(small) ──▶ ×(small) ──▶ ... ──▶ ×(small) ──▶ ∂L/∂h_1
              step n→n-1    step n-1→n-2   step n-2→n-3          step 2→1

   one small multiplication  → barely shrinks
   twenty small multiplications in a row → shrinks toward ~0

   0.6 × 0.6 = 0.36
   0.6 × 0.6 × 0.6 × 0.6 = 0.13
   0.6^20                = 0.00000036   ← practically nothing left
```

## The everyday version

- Think of a rumor passed down a line of 50 people, each person retelling it slightly more quietly than the last. By person 50, the "volume" of the original message is a whisper, even though each individual step only lost a little.
- An RNN's gradient — the signal that says "here's how much to adjust the weights, and in which direction" — has to travel backward through the network the same way, one time step at a time, using the chain rule from [13.2](../13-backpropagation/02-the-chain-rule-without-the-notation.md): the effect of step 1 on the final error is the *product* of many local effects, one per step in between.
- Each local step multiplies the gradient by a number that's usually less than 1 (a consequence of the `tanh` squashing from [17.2](02-the-rnn-hidden-state.md) and the recurring weight `Wh`). Multiplying a lot of numbers that are each a bit less than 1 makes the product shrink *fast* — not linearly, but exponentially with the number of steps.
- The result: by the time the gradient has traveled back 20, 50, or 100 steps, it's effectively zero. The network gets almost no learning signal telling it "that thing 50 steps ago mattered" — even if it genuinely did.

## Why this specifically hurts long sequences

- A short sequence (5–10 steps) doesn't suffer much — the gradient hasn't had many chances to shrink.
- A long sequence (a paragraph, a long time series) is where it breaks down: the RNN can pick up short-range patterns just fine, but it effectively **can't learn dependencies that span dozens of steps**, because the training signal connecting a distant cause to its effect has vanished before it gets there.
- This is a training problem, not a capacity problem — the hidden state *could* in principle store the information; the network just never gets a strong enough nudge, via gradient descent ([5.2](../05-how-machines-learn/02-gradient-descent-step-by-step.md)), to learn to store it.

## From words to math

| plain English | symbol | meaning |
|---|---|---|
| "how much does step 1 affect the final error" | `∂L/∂h_1` | the gradient we need for learning |
| "chain rule, one link per time step" | `∂L/∂h_1 = ∂L/∂h_n · ∂h_n/∂h_(n-1) · ... · ∂h_2/∂h_1` | product of many local derivatives |
| "each link is usually a bit less than 1" | each `∂h_t/∂h_(t-1)` term | shrinks the running product |
| "n small numbers multiplied together" | (something `< 1`)`^n` | shrinks toward 0 exponentially fast as `n` grows |

```
   if each step shrinks the gradient by a factor of about 0.6,
   and the dependency spans 20 steps:

   0.6^20 ≈ 0.0000004     →  effectively no learning signal survives
```

**Check yourself:** If each backward step through time multiplies the gradient by roughly 0.9 instead of 0.6, does the vanishing problem get better, worse, or does it just take longer to show up over a long enough sequence?

**Next:** [17.4 — LSTM Gates](04-lstm-gates.md)
