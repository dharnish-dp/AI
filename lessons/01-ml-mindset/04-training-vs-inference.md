# 1.4 — Training vs. Inference

**One-sentence idea:** training is the (slow, one-time) process of turning the knobs; inference is the (fast, repeated) process of actually using the model afterward.

**Builds on:** [1.3 — Types of Learning](03-types-of-learning.md)

## The picture

```
TRAINING  (slow, happens once)              INFERENCE  (fast, happens every time)
─────────────────────────────               ─────────────────────────────────────

  labeled examples                                one new input (x)
        │                                                │
        ▼                                                ▼
  ┌───────────────┐                              ┌───────────────┐
  │  adjust knobs │  ◀── repeat thousands         │  f(x; θ*)     │
  │  (θ changes)  │      of times                 │  (θ* is fixed) │
  └───────────────┘                              └───────────────┘
        │                                                │
        ▼                                                ▼
   final knobs (θ*)  ─────────────────▶            one prediction (ŷ)
```

## The everyday version

Think of training for a driving test versus actually driving afterward.

- **Training:** you practice for weeks. You make mistakes, get corrected, and slowly get better. This phase is effortful and happens once (or occasionally, when you want to improve further).
- **Inference:** once you've passed, you just drive. No more correcting your technique against an instructor — you're applying what you already learned, quickly, to a new situation you've never seen before (a new street, a new intersection).

A model works the same way:

- **Training** = show it labeled examples, measure how wrong its guesses are, adjust its knobs to be less wrong. Done once, and it can take anywhere from seconds to weeks depending on the model.
- **Inference** = give the *trained* model a brand-new input it has never seen, and ask for its answer. The knobs don't change. This happens every single time the model is actually used, and it needs to be fast.

## Seeing the split in code

Most ML libraries mirror this split directly in their naming:

```python
model.fit(training_inputs, training_answers)   # training: knobs get adjusted
model.predict(new_input)                        # inference: knobs stay fixed
```

`fit` is the slow, one-time learning step. `predict` is what you call afterward, over and over, on data the model has never seen.

## From words to math

Using `ŷ = f(x; θ)` from [1.2](02-what-is-a-model.md):

| Phase | What it computes | What changes |
|---|---|---|
| Training | `θ* = argmin_θ L(θ)` | `θ` — searches over knob settings |
| Inference | `ŷ = f(x; θ*)` | nothing — `θ*` is now frozen |

The asterisk is the entire distinction, in one symbol: training's *job* is to produce `θ*`; inference only ever *uses* `θ*`, and never touches it again.

**Check yourself:** If a spam filter has already been trained and you send it one new email to check, is that training or inference? What if you later retrain it on six months of new email data?

**Next:** Module 1 complete. Continue to Module 2 — Vectors and Matrices (see [00-course-map.md](../00-course-map.md); not yet rewritten in this format).
