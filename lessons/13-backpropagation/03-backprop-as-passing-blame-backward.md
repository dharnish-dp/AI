# 13.3 — Backprop: Passing Blame Backward

**One-sentence idea:** backpropagation computes every weight's entry in the gradient by starting at the loss and multiplying local effects backward through the network, one layer at a time, using the chain rule from the last lesson.

**Builds on:** [13.2 — The Chain Rule, Without the Notation](02-the-chain-rule-without-the-notation.md)

## The picture

```
   FORWARD PASS (left to right — builds the guess):

   input ──▶ [layer 1] ──▶ [layer 2] ──▶ prediction ──▶ loss

   BACKWARD PASS (right to left — assigns blame):

   ∂L/∂w¹  ◀── [layer 1] ◀── [layer 2] ◀── ∂L/∂prediction ◀── loss
      ▲                         ▲
      │                         │
   local effect of        local effect of layer 2's
   layer 1's weight,       weight on the prediction
   MULTIPLIED by           (needed no chain — it feeds
   everything already      the prediction directly)
   passed back from
   downstream

   Nothing is recomputed from scratch — each layer reuses the
   blame signal handed to it from the layer just after it.
```

## The everyday version

- Picture the assembly-line factory from [13.1](01-whose-fault-was-the-error.md) again, but now actually assigning blame instead of just noticing it exists.
- You start at the end: "the finished product is defective by this much." That's the loss.
- You ask painting: "given how sensitive the final product is to what you do, how much is this defect your fault?" Painting answers using its own local effect — this is one chain-rule link.
- Painting then hands welding a number: "here's how much the final defect traces back to whatever *I* received from you." Welding multiplies that by its own local effect, and passes an updated number back to cutting.
- Each station never needs to know anything about the stations before it — it just needs the blame signal handed to it from downstream, and its own local effect. That's the entire mechanism, repeated once per layer, moving backward.
- This is why it's called *back*-propagation: the forward pass computes the guess left to right; the backward pass computes blame right to left, exactly reversing direction.

## Why this is efficient

- The naive way to get `∂L/∂w` for one weight is to nudge that weight slightly, rerun the whole forward pass, and see how much the loss moved — repeated separately for every single weight.
- A network with a million weights would need on the order of a million extra forward passes just to get one gradient. Completely impractical.
- Backprop instead computes the blame signal *once per layer*, reuses it for every weight in that layer, and passes it backward. One forward pass and one backward pass yield the gradient for every weight at once — this is exactly `∇L(θ)` from [3.3 — The Gradient](../03-rate-of-change-and-gradients/03-the-gradient.md), computed all at once instead of one entry at a time.

## Worked example — a tiny 2-layer network

```
   Setup: one input x, layer 1 weight w1, layer 2 weight w2, no bias, no activation.
     x = 2,  w1 = 3,  w2 = 4,  target y = 30

   FORWARD PASS
     h  = w1 × x   = 3 × 2  = 6         (layer 1's output)
     ŷ  = w2 × h   = 4 × 6  = 24        (layer 2's output = final prediction)
     L  = (y - ŷ)² = (30-24)² = 36      (squared-error loss)

   BACKWARD PASS — start at the loss, move backward one layer at a time

   Step 1 — blame at the prediction (no chain needed yet, L touches ŷ directly):
     ∂L/∂ŷ = -2(y - ŷ) = -2(30-24) = -12

   Step 2 — blame for w2 (w2 feeds ŷ directly — one chain-rule link):
     ∂ŷ/∂w2 = h = 6
     ∂L/∂w2 = ∂L/∂ŷ × ∂ŷ/∂w2 = -12 × 6 = -72

   Step 3 — pass blame backward, through w2, to h:
     ∂ŷ/∂h = w2 = 4
     ∂L/∂h = ∂L/∂ŷ × ∂ŷ/∂h = -12 × 4 = -48

   Step 4 — blame for w1 (w1 feeds h directly — reuse ∂L/∂h from step 3):
     ∂h/∂w1 = x = 2
     ∂L/∂w1 = ∂L/∂h × ∂h/∂w1 = -48 × 2 = -96
```

Notice `∂L/∂h` (step 3) was computed once and then reused to get `∂L/∂w1` — that reuse is the entire efficiency trick. Both gradients, `∂L/∂w1 = -96` and `∂L/∂w2 = -72`, are now ready to hand to gradient descent ([5.2](../05-how-machines-learn/02-gradient-descent-step-by-step.md)), exactly the way the single-weight example there used one `dL/dw` — this is the same update rule, just with one gradient entry per weight instead of one weight total.

## From words to math

| Plain English | Symbol |
|---|---|
| blame handed down from everything after this layer | `∂L/∂(this layer's output)` |
| this layer's own local effect | `∂(this layer's output)/∂w` |
| this weight's full share of blame | multiply the two, per the chain rule from [13.2](02-the-chain-rule-without-the-notation.md) |

```
   ∂L/∂w  =  (∂L/∂output-of-this-layer)  ×  (∂output-of-this-layer/∂w)
              ───────────────┬────────              ────────┬────────
              handed backward from the             computed locally,
              layer just downstream                right here
```

Repeating this one step per layer, moving from the loss backward to the first layer, produces every entry of `∇L(θ)` — this *is* how `∇L(θ)` gets computed for a real network, not just a conceptual stand-in for it.

**Check yourself:** In the worked example, why does step 4 (computing `∂L/∂w1`) not need to redo the chain-rule multiplication back through the loss and `ŷ` from scratch?

**Next:** Module 13 complete. Continue to Module 14 — Optimization (see [00-course-map.md](../00-course-map.md); not yet rewritten in this format).
