# 16.3 — Pooling

**One-sentence idea:** pooling shrinks a feature map by keeping only the strongest signal in each small region and throwing the rest away.

**Builds on:** [16.2 — Convolution](02-convolution.md)

## The picture

```
   a feature map from a convolution (16.2)     max pooling, 2×2 windows

   ┌────┬────┬────┬────┐
   │  1 │  3 │  2 │  0 │           ┏━━━━┳━━━━┓┬────┐
   ├────┼────┼────┼────┤           ┃  1 ┃  3 ┃│  2 │      window 1: max(1,3,4,6) = 6
   │  4 │  6 │  1 │  5 │    →      ┣━━━━╋━━━━┫┼────┤
   ├────┼────┼────┼────┤           ┃  4 ┃  6 ┃│  1 │
   │  0 │  2 │  9 │  1 │           ┗━━━━┻━━━━┛┴────┘
   ├────┼────┼────┼────┤
   │  7 │  1 │  3 │  8 │           result, one number per window:
   └────┴────┴────┴────┘
                                   ┌───┬───┐
   4×4 feature map                │ 6 │ 5 │     ← shrunk to 2×2
                                   ├───┼───┤       (each cell is the loudest
                                   │ 7 │ 9 │        signal in its 2×2 patch)
                                   └───┴───┘
```

## The everyday version

- Imagine four smoke detectors in one room, and you only care whether *any* of them went off — not the average, not which specific one. You'd report "did the loudest one trigger?", not "what's the mean reading across all four?"
- Max pooling does exactly that to a feature map: it slides a small window (commonly 2×2) across it, and at each stop keeps only the single largest number in that window, discarding the other three.
- The result is a smaller grid — half the height and half the width, for a 2×2 window with no overlap — that still records *where* the strongest activations were, just at coarser resolution.

## Why "keep the strongest" instead of "keep everything"

- A feature map entry is large exactly where the filter's pattern was strongly present (recall 16.2 — a big dot product means the patch looked a lot like whatever the filter detects).
- For most tasks, what matters is *whether* a pattern showed up nearby, not its exact pixel-perfect position. A cat's eye edge one pixel to the left or right is still a cat's eye edge.
- Pooling deliberately throws away that pixel-perfect precision in exchange for two things:
  - **Smaller feature maps** — half the height and width means a quarter of the numbers for the next layer to process, which keeps the network from getting slower and slower as more convolution layers are stacked.
  - **A little tolerance to shifting** — if the strongest signal moves by one pixel between two photos of the same object, pooling can still report the same "loudest" value, since it was already only keeping the max over a small neighborhood.

## Max pooling vs. average pooling

- **Max pooling** keeps the single largest value in each window — good at asking "did this pattern fire *anywhere* in this neighborhood?" This is the default used in most CNNs.
- **Average pooling** keeps the mean of the window instead — smooths things out rather than picking a winner. Used less often inside a network, but a special case called *global* average pooling (averaging an entire feature map down to one number) is common at the very end of a CNN, right before the final decision layer.

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| a feature map | `Y ∈ ℝ^(H×W)` | the output of a convolution, from [16.2](02-convolution.md) |
| pooling window size | `k` (e.g. `k=2`) | how many rows/columns each window spans |
| max pooling | `P[i,j] = max(window at i,j)` | largest value among the `k×k` numbers in that window |
| output shape | roughly `H/k × W/k` | shrinks in proportion to the window size |

**Check yourself:** A 2×2 max-pooling window slides over the patch `[[2, 8], [5, 1]]`. What single number comes out, and what does that number tell you about which corner of the patch had the strongest signal?

**Next:** [16.4 — A Typical CNN, Layer by Layer](04-a-typical-cnn-layer-by-layer.md)
