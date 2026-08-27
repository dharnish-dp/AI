# 26.3 — LoRA: Finetuning Without Touching Every Weight

**One-sentence idea:** instead of updating a giant weight matrix directly, LoRA learns two much smaller matrices whose product approximates the needed change — so finetuning updates far fewer numbers.

**Builds on:** [26.2 — What Actually Changes During Finetuning](02-what-actually-changes-during-finetuning.md)

## The picture

```
   FULL FINETUNING                          LoRA

   W  (huge, e.g. 4096×4096)                W  (same huge matrix — FROZEN, untouched)
   ┌───────────────────┐                    ┌───────────────────┐
   │                   │                    │                   │
   │   every one of     │                    │   never updated    │
   │   16.7M numbers    │                    │   during training   │
   │   gets updated      │                    │                   │
   │                   │                    └───────────────────┘
   └───────────────────┘                             +
                                             A          B
   ΔW = update, SAME size as W              ┌────┐    ┌──────────┐
   → 16.7M new numbers to                   │skinny│ @ │  skinny  │  =  ΔW (approx.)
     store and learn                        │matrix│   │  matrix  │      same shape as W,
                                             └────┘    └──────────┘      but built from far
                                             (r×4096)   (4096×r)         fewer free numbers
                                             r is small, e.g. 16
```

## The everyday version

- Think of `W` as a giant, detailed rulebook the model has already memorized (millions of entries). Rewriting the *entire* rulebook for one new task is slow and wasteful — most of it doesn't need to change at all.
- LoRA instead writes a short "patch note": a small set of adjustments that, when combined with the original rulebook, produces almost the same effect as rewriting it — without ever touching the original.
- That patch note is built from two small matrices, `A` and `B`. Multiplying them back together (`A @ B`) reconstructs something the *same shape* as the full update `ΔW` would have been — but `A` and `B` together hold far fewer numbers than `ΔW` does.
- The original weights `W` stay completely frozen. Only the tiny `A` and `B` matrices get trained.

## Why the matrix shapes make this cheap

- Recall the shape rule for matrix multiplication from [2.4 — Matrix Multiplication](../02-vectors-and-matrices/04-matrix-multiplication.md): `(m × k) @ (k × n) = (m × n)`, and the inner dimensions must match.
- If `W` has shape `(d_out × d_in)`, a full update `ΔW` needs the same shape — `d_out × d_in` free numbers to store and adjust.
- LoRA picks a small number `r` (the "rank") and builds `B` with shape `(d_out × r)` and `A` with shape `(r × d_in)`. Their product `B @ A` is `(d_out × d_in)` — the correct shape to add to `W` — but the *number of free values* in `B` and `A` combined is only `r × (d_out + d_in)`.
- When `r` is small (say 16) and `d_out`/`d_in` are large (say 4096), that combined count is tiny next to the full `d_out × d_in`. Fewer numbers to store means fewer numbers to compute gradients for and fewer numbers the optimizer has to track — which is exactly where a training run's memory and compute go.
- This only works because weight *updates* during finetuning tend to be far simpler than the weights themselves — the change needed for a narrow new task doesn't require the full richness of the original matrix, so a low-rank approximation captures most of what matters.

## What you actually train

- `W` (the pretrained weights) — frozen. This is the huge object from [20.2 — Transfer Learning](../20-pretraining-and-finetuning/02-transfer-learning.md); LoRA never disturbs it.
- `A` and `B` — small, and these are the *only* things the gradient-descent loop from [26.2](02-what-actually-changes-during-finetuning.md) actually updates.
- At inference time, the model effectively uses `W + B@A` in place of `W` — close to the effect of full finetuning, at a fraction of the training cost.
- Because so few numbers change, and the original `W` never moves, LoRA also tends to preserve the model's general pretrained abilities better than updating every weight directly would.

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| original weight matrix | `W`, shape `(d_out × d_in)` | frozen throughout training |
| the change full finetuning would need | `ΔW`, same shape as `W` | `d_out × d_in` free numbers |
| LoRA's two skinny matrices | `A` (shape `r × d_in`), `B` (shape `d_out × r`) | together approximate `ΔW` |
| LoRA's approximation | `ΔW ≈ B @ A` | valid by the shape rule from [2.4](../02-vectors-and-matrices/04-matrix-multiplication.md): inner dimension `r` matches |
| effective weight used at inference | `W + B@A` | frozen part + small learned patch |

```
free numbers in ΔW directly     =  d_out × d_in        (huge)
free numbers in A and B combined =  r × (d_out + d_in)  (small, since r << d_out, d_in)
```

**Check yourself:** If `W` is a 4096×4096 matrix and LoRA uses rank `r = 8`, roughly how many free numbers does LoRA need to learn compared to updating the full matrix directly — and which part of `W` never gets touched during training?

**Next:** Module 26 complete. Continue to Module 27 — AI Agents (see [00-course-map.md](../00-course-map.md); not yet rewritten in this format).
