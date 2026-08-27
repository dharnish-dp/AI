# 13.1 — Whose Fault Was the Error?

**One-sentence idea:** when a multi-layer network is wrong, every single weight in every layer needs its own answer to "how much was this particular weight to blame?"

**Builds on:** [12.4 — The Forward Pass, Step by Step](../12-neural-networks-from-scratch/04-the-forward-pass-step-by-step.md)

## The picture

```
   INPUT → [layer 1 weights] → [layer 2 weights] → [layer 3 weights] → prediction → ERROR

   The forward pass builds the guess by pushing numbers left to right.
   The error shows up only at the very end.

   But EVERY weight, all the way back at layer 1, helped shape that
   final guess — so every weight shares some of the blame:

   layer 1 weight  ──┐
   layer 1 weight  ──┼─▶ layer 2 weight ──┐
   layer 1 weight  ──┘                    ├─▶ layer 3 weight ──▶ ERROR
   layer 2 weight  ───────────────────────┘

   Question this module answers: how much blame does EACH ONE get?
```

## The everyday version

- Imagine a factory assembly line with three stations: cutting, welding, painting. A finished product comes out defective.
- The defect wasn't caused by only the painting station — maybe the cut was slightly off, which made the weld crooked, which made the paint uneven. All three stations contributed, just by different amounts.
- To actually fix the factory, you can't just yell "do better" at everyone equally. You need to figure out: how much of this defect traces back to cutting? How much to welding? How much to painting?
- A multi-layer network has the same structure. The forward pass ([12.4](../12-neural-networks-from-scratch/04-the-forward-pass-step-by-step.md)) is the assembly line: raw input goes through layer 1, then layer 2, then layer 3, and a final prediction comes out. The loss ([5.1](../05-how-machines-learn/01-what-training-actually-does.md)) measures the defect.

## Why "just fix the last layer" doesn't work

- It's tempting to think only the last layer's weights matter, since they produce the final number directly.
- But the last layer only ever sees what the earlier layers handed it. If layer 1's weights are producing garbage features, layer 3 can't rescue the prediction no matter how it's tuned.
- So layer 1's weights are just as responsible for the final error as layer 3's weights — they're responsible *indirectly*, through everything downstream that used their output.
- Training a network means updating **every** weight in **every** layer, each by an amount proportional to how much that specific weight actually contributed to the mistake.

## What "amount of blame" really means

- Recall from [3.3 — The Gradient](../03-rate-of-change-and-gradients/03-the-gradient.md): the gradient is one number per weight, `∂L/∂w`, answering "if I nudge this one weight a tiny bit, how much does the loss move?"
- "Blame" is exactly that number. A weight with a large `∂L/∂w` is heavily responsible for the current error; a weight near zero had almost no effect.
- The hard part isn't the *concept* of blame — it's the *arithmetic*. A weight buried in layer 1 doesn't touch the loss directly; it only affects the loss by first affecting layer 2, which affects layer 3, which affects the prediction, which affects the loss. That's a chain of effects, not a direct one.

## From words to math

| Plain English | Symbol | Where it's defined |
|---|---|---|
| the number a layer-1 weight needs | `∂L/∂w¹` | a gradient entry, from [3.3](../03-rate-of-change-and-gradients/03-the-gradient.md) |
| but it only affects `L` *through* everything downstream | `w¹ → layer1 output → layer2 output → ... → L` | the forward-pass chain from [12.4](../12-neural-networks-from-scratch/04-the-forward-pass-step-by-step.md) |
| the tool for multiplying effects through a chain like this | the chain rule | next lesson |

The rest of this module answers one question: given that every weight only affects the loss through a chain of downstream steps, how do you actually compute `∂L/∂w` for a weight buried deep inside the network? The tool that makes this possible is the chain rule — the subject of the next lesson.

**Check yourself:** In a 3-layer network, does a layer-1 weight affect the final loss directly, or only through the layers that come after it?

**Next:** [13.2 — The Chain Rule, Without the Notation](02-the-chain-rule-without-the-notation.md)
