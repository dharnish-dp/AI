# 2.5 — Why ML Uses Matrices

**One-sentence idea:** matrices let a computer process thousands of examples in one operation instead of looping over them one at a time, which is the difference between fast and unusably slow.

**Builds on:** [2.4 — Matrix Multiplication](04-matrix-multiplication.md)

## The picture

```
ONE LOOP, ONE WINDOW                    ONE MATRIX MULTIPLY, MANY LANES
─────────────────────                   ──────────────────────────────

  row1 ──▶ [window] ──▶ done              row1 ─┐
  row2 ──▶ [window] ──▶ done              row2 ─┤
  row3 ──▶ [window] ──▶ done              row3 ─┼─▶ [hardware built for this] ─▶ all done
   ...      (one                          row4 ─┤    (dozens processed per
  row1000    at a                         row5 ─┘     instruction, at once)
             time)                        ...
```

## The everyday version

- Picture two ways to serve 1,000 people lunch: hand each tray out one at a time through a single window, or open ten windows and serve everyone in parallel.
- Same total food, same total people — very different total time.
- A plain loop that predicts one house at a time is the single window.
- Matrix multiplication is the ten windows: specialized, highly-optimized hardware processes an entire batch of rows together, dramatically faster than Python looping row by row.

## Why this is worth knowing, not just trivia

This is why every ML library — scikit-learn, PyTorch, TensorFlow — is built around vectors and matrices rather than plain Python lists and loops. It's not a stylistic preference; a dataset of a million examples processed one row at a time in a loop can be 100-1000x slower than the exact same computation done as one matrix multiplication. Whenever you see ML code written with `X @ w` instead of a `for` loop, that's this idea in action.

## From words to math

- Predicting `m` rows, each with `n` features, always needs at least `m × n` multiplications — that's `O(mn)` work, and no engineering trick makes the *amount* of arithmetic smaller (you genuinely have that many numbers to combine).
- What vectorization changes is the *constant factor* in front of that `O(mn)`:

```
Python loop:     O(mn) multiplications, done one at a time
                 through a slow interpreter
                          │
                          │  same big-O,
                          ▼  ~100-1000× smaller constant
X @ w:           O(mn) multiplications, done dozens at a
                 time by hardware built for exactly this
```

Same total work, on paper — wildly different wall-clock time in practice, which is exactly the gap you saw in [2.4](04-matrix-multiplication.md).

**Check yourself:** Why would training a model on a million examples with a Python `for` loop be impractical, even though it would eventually produce the correct answer?

**Next:** Module 2 complete. Continue to Module 3 — Rate of Change and Gradients (see [00-course-map.md](../00-course-map.md); not yet rewritten in this format).
