# 16.2 — Convolution

**One-sentence idea:** a convolution is a small filter that slides across the whole image, computing one dot product at every position it stops on.

**Builds on:** [16.1 — Why Images Need a Different Kind of Network](01-why-images-need-a-different-kind-of-network.md)

## The picture

```
   the image (a matrix, 2.2)              a 3×3 filter, sliding

   ┌───┬───┬───┬───┬───┐
   │ 1 │ 0 │ 1 │ 2 │ 0 │        step 1:            step 2 (slid right one):
   ├───┼───┼───┼───┼───┤        ┏━━━┳━━━┳━━━┓┬───┐  ┌───┏━━━┳━━━┳━━━┓───┐
   │ 0 │ 1 │ 0 │ 1 │ 1 │        ┃ 1 ┃ 0 ┃ 1 ┃│ 2 │  │ 1 ┃ 0 ┃ 1 ┃ 2 ┃ 0 │
   ├───┼───┼───┼───┼───┤        ┣━━━╋━━━╋━━━┫┼───┤  ├───┣━━━╋━━━╋━━━┫───┤
   │ 1 │ 0 │ 1 │ 0 │ 1 │   →    ┃ 0 ┃ 1 ┃ 0 ┃│ 1 │  │ 0 ┃ 1 ┃ 0 ┃ 1 ┃ 1 │
   ├───┼───┼───┼───┼───┤        ┣━━━╋━━━╋━━━┫┼───┤  ├───┣━━━╋━━━╋━━━┫───┤
   │ 2 │ 1 │ 0 │ 1 │ 0 │        ┃ 1 ┃ 0 ┃ 1 ┃│ 0 │  │ 1 ┃ 0 ┃ 1 ┃ 0 ┃ 1 │
   ├───┼───┼───┼───┼───┤        ┗━━━┻━━━┻━━━┛┴───┘  └───┗━━━┻━━━┻━━━┛───┘
   │ 0 │ 1 │ 1 │ 0 │ 1 │           filter sits here     ...then here
   └───┴───┴───┴───┴───┘           dot-product it          dot-product it
                                    with these 9 pixels     with these 9 pixels
                                    → ONE output number     → next output number

   slide the same 9-number filter across every position → one output
   number per position → a whole grid of outputs, the "feature map"
```

## The everyday version

- Imagine a stencil the size of a coin, with a pattern cut into it — say, a plus-sign shape. You lay it over a sheet of graph paper covered in shading and ask, at each spot, "how well does the shading under the stencil match a plus sign right now?"
- You slide the coin one square to the right, ask the same question, slide again, ask again — across the entire sheet.
- The answer at each spot is one number. Collect all those numbers, in the same grid positions you asked them at, and you get a new, smaller grid: a map of "how plus-sign-like is this spot?" everywhere in the image.
- That's a convolution. The "stencil" is called a **filter** (or **kernel**), and the output grid is called a **feature map**.

## The dot product, one patch at a time

- At each position, the filter and the patch of image underneath it are lined up number-for-number, multiplied pairwise, and summed — exactly the dot product from [2.3 — The Dot Product](../02-vectors-and-matrices/03-the-dot-product.md), just reshaped from a flat list into a small square.
- A high output means the patch of image looks a lot like whatever pattern the filter encodes (a vertical edge, a patch of one color, a corner). A low or negative output means it doesn't.
- Crucially: **it is the same 9 filter numbers at every position.** The filter that checks for a vertical edge in the top-left corner is the exact same filter checking for a vertical edge in the bottom-right corner. This directly answers the two problems from lesson 16.1:
  - **Fewer weights** — one 3×3 filter is 9 numbers total, reused everywhere, instead of a separate weight for every pixel.
  - **Spatial structure preserved** — the filter only ever looks at a small neighborhood of pixels at a time, so "which pixels are next to which" is exactly what it's built to use.

```python
import numpy as np

patch  = np.array([[1, 0, 1],
                    [0, 1, 0],
                    [1, 0, 1]])
filt   = np.array([[1,  0, -1],
                    [1,  0, -1],
                    [1,  0, -1]])          # a vertical-edge detector

output = np.sum(patch * filt)              # element-wise multiply, then sum
print(output)                              # 4 — the dot product for this one position
```

## What a filter "learns" to detect

- A filter isn't hand-designed — its 9 numbers start random and are adjusted by training (the same gradient descent from [5.2 — Gradient Descent, Step by Step](../05-how-machines-learn/02-gradient-descent-step-by-step.md)), just like the weights in a plain layer.
- A real CNN uses many filters in the same layer — one might end up detecting vertical edges, another horizontal edges, another a particular color blob. Each filter produces its own feature map, so one convolution layer outputs a *stack* of feature maps, one per filter.

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| the image | `X` | a matrix (or stack of matrices, for color) |
| the filter | `K` | a small matrix, e.g. `3×3` |
| output at one position | `Y[i,j] = Σ X_patch · K` (element-wise, summed) | the dot product between the filter and the patch of image it's currently sitting on |
| sliding | `Y[i,j]` for every valid `(i, j)` | repeat the dot product at every position → the feature map `Y` |

**Check yourself:** If a 3×3 filter's numbers are almost identical to the 3×3 patch of image it's currently sitting on, will the dot product at that position be large or small — and what does that tell you the filter is "looking for"?

**Next:** [16.3 — Pooling](03-pooling.md)
