# 14.3 — Momentum

**One-sentence idea:** momentum lets each step remember which direction you were already moving, so consistent progress builds up speed instead of getting reset every time.

**Builds on:** [14.2 — Learning Rate](02-learning-rate.md)

## The picture

```
   PLAIN GRADIENT DESCENT                  WITH MOMENTUM
   (re-aims from scratch each step)        (carries velocity forward)

   start                                   start
     ●                                       ●
      ╲   step 1 (feels slope, moves)          ╲   step 1 (small nudge)
       ●                                         ●
      ╱   step 2 (feels slope AGAIN,              ╲   step 2 (nudge + old
     ●     re-decides direction from scratch)      ●    direction → bigger move)
      ╲                                             ╲
       ●   step 3 (bounces sideways in a              ●  step 3 (still building
      ╱     narrow valley — no memory of              ╲   up speed downhill)
     ●      which way it was already going)            ●●●━━━●___
                                                          smooth, accelerating
   zig-zags across a narrow valley,                      descent along the
   wasting steps bouncing side to side                    valley's true direction
```

## The everyday version

- Picture two balls released on the same downhill slope.
  - **Ball with no momentum:** at every point, it stops completely, looks around, and re-decides which way is downhill from a standstill — over and over. In a narrow, curving valley it wastes motion bouncing wall to wall.
  - **Ball with momentum:** it just rolls. Gravity keeps pulling it downhill, and because it's already moving, each new push in the *same* general direction adds to its existing speed. A push sideways doesn't fully redirect it — its existing motion keeps carrying it mostly the way it was already going.
- A rolling ball builds up speed on a long, consistent downhill stretch, and doesn't get rattled by small bumps or a single noisy push in a slightly wrong direction.

## Why this matters for training

- Real loss surfaces are rarely simple bowls — they often have narrow valleys that are steep on one side and only gently sloped along the valley's floor (see the ravine problem this creates for plain gradient descent).
- Plain gradient descent, from [14.1](01-gradient-descent-at-neural-network-scale.md) and [3.4](../03-rate-of-change-and-gradients/04-gradient-descent.md), only ever looks at the *current* gradient. In a narrow valley, the current gradient mostly points across the valley (steep direction), not along it — so plain gradient descent oscillates back and forth across the valley walls while barely creeping along its length.
- Momentum fixes this by keeping a running "velocity" — a blend of the current gradient and all the recent gradients before it.
  - Gradients that keep pointing the same way (along the valley floor) reinforce each other and accumulate into real speed.
  - Gradients that flip back and forth (across the valley walls) partially cancel out in the average, damping the oscillation.

```
velocity = 0.9 × (old velocity) + 0.1 × (current gradient)
weight   = weight - learning_rate × velocity        ← step using the BLENDED
                                                        direction, not just
                                                        this instant's gradient
```

- The `0.9` means the ball has a lot of "inertia" — it mostly keeps going the way it was going, and only lets the newest gradient nudge it a little.

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| the running velocity, updated each step | `v` | a smoothed, exponentially-weighted average of recent gradients |
| how much old velocity survives each step | `β` (beta), typically `0.9` | 90% old momentum kept, 10% new gradient blended in |
| the current gradient | `∇L(θ)` | same gradient as always, from [3.3](../03-rate-of-change-and-gradients/03-the-gradient.md) |
| the weight update | `θ ← θ - η·v` | same shape as [3.4](../03-rate-of-change-and-gradients/04-gradient-descent.md)'s update, but stepping using `v` instead of the raw gradient |

```
   v  ←  β·v  +  (1-β)·∇L(θ)     (blend old velocity with new gradient)
   θ  ←  θ  -  η·v                (step using the blended velocity)
```

**Check yourself:** In a narrow valley, why does momentum keep building speed along the valley floor but not across the valley walls?

**Next:** [14.4 — Adam](04-adam.md)
