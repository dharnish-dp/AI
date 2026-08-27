# 15.3 — Dropout

**One-sentence idea:** during training, randomly turning off a different chunk of the network on every step forces the remaining parts to work well without relying on any one piece.

**Builds on:** [15.2 — L1 and L2 Penalties](02-l1-l2-penalties.md)

## The picture

```
   normal step                    dropout step (p = 0.5)         next dropout step
   (every neuron active)          (half switched off, at random)  (a DIFFERENT half off)

   [●  ●  ●  ●]                   [●  ✕  ●  ✕]                    [✕  ●  ●  ✕]
      │  │  │  │                     │     │                         │  │
      ▼  ▼  ▼  ▼                     ▼     ▼                         ▼  ▼
    next layer                    next layer                      next layer

   every neuron can              a random subset carries          a DIFFERENT random
   lean on every other            the whole layer's job            subset carries it
   neuron next to it              this step                        the following step
```

## The everyday version

- Imagine a sports team's coach runs practice drills where, on any given day, a random subset of starters simply doesn't show up.
- If the team only ever practiced at full strength, they might build plays that depend entirely on one star player being on the field — and fall apart the moment that player is injured or double-marked during the real game.
- By practicing with random players missing every session, every remaining player has to learn to cover more ground and every play has to work with many different lineups — no single player becomes a single point of failure.
- Come game day, everyone plays (nobody is actually left out) — but the team is far more resilient, because training forced redundancy into how they play together.
- Dropout does exactly this to a neural network: during training, a random fraction of neurons in a layer are zeroed out on every single step, so no neuron can "assume" any particular teammate will always be there to lean on.

## What actually happens, step by step

- Pick a rate `p` (e.g. `p = 0.5`) — the fraction of neurons to silence on this step.
- For each training step, randomly select that fraction of neurons in the layer and force their output to `0`, as if they didn't exist.
- Run the forward pass and the gradient step (from [14.1](../14-optimization/01-gradient-descent-at-neural-network-scale.md)) as normal — the remaining active neurons and their weights are the only ones updated this step.
- Pick a brand-new random subset to silence on the *next* step. Over many steps, every neuron gets dropped sometimes and kept active other times.
- **At prediction time (inference), dropout is turned off entirely** — every neuron is active, exactly the way "everyone plays on game day" works above. The network that emerges from this training process is one where every neuron is useful, but not indispensable.

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| fraction of neurons silenced this step | `p` | e.g. `p = 0.5` → half the layer is zeroed |
| a layer's raw output before dropout | `[a₁, a₂, a₃, a₄]` | normal activations |
| the same layer, mid-training, with dropout applied | `[a₁, 0, a₃, 0]` | a random half zeroed for this step only |
| at inference | `[a₁, a₂, a₃, a₄]` | dropout OFF — nothing is zeroed |

```
training step:    output = mask ⊙ activations     (mask is random 0s and 1s, redrawn every step)
inference:         output = activations              (mask removed — every neuron active)
```

**Check yourself:** Why does turning dropout off at inference time make sense, given that the goal during training was to prevent any single neuron from becoming indispensable?

**Next:** [15.4 — Early Stopping](04-early-stopping.md)
