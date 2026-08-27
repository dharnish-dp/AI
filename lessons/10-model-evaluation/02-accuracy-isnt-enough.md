# 10.2 — Accuracy Isn't Enough

**One-sentence idea:** on data where one outcome is rare, a model can score high on plain accuracy while being completely useless at the thing you actually care about.

**Builds on:** [10.1 — Why You Never Test on Training Data](01-why-you-never-test-on-training-data.md)

## The picture

```
   1000 patients screened. Only 20 actually have the disease (2%).

   LAZY MODEL: always predicts "healthy," no matter what.

   ┌────────────────────────────────────────────────────┐
   │  980 healthy people  →  correctly called healthy   │  ✓ counted as "correct"
   │   20 sick people     →  WRONGLY called healthy      │  ✗ every single one missed
   └────────────────────────────────────────────────────┘

   Accuracy = 980 / 1000 = 98%   ← looks fantastic
   But it caught ZERO of the 20 sick patients — the one thing
   the model exists to do.
```

## The everyday version

- Accuracy answers one question: *"out of everything, what fraction did I get right?"*
- That question is fine when both outcomes are roughly equally common. It falls apart when one outcome is rare — because a model that just guesses the common answer every time still racks up a huge number of "correct" guesses for free.
- A rare-disease screener, a fraud detector, a spam filter — all of these have one outcome (disease, fraud, spam) that's much less common than the other. Accuracy alone hides exactly how the model performs on the rare, important case.
- You need two sharper questions instead, each asking about a different way the model can be wrong.

## Two sharper questions

- **Precision** — of everything the model flagged as positive, how many actually were? This is about **false alarms**. Low precision means the model cries wolf a lot.
- **Recall** — of everything that actually was positive, how many did the model catch? This is about **misses**. Low recall means real cases slip through.
- These two trade off against each other: a model that flags *everyone* as diseased has perfect recall (catches all 20 sick patients) but terrible precision (buried in false alarms). A model that flags almost no one can have great precision but terrible recall.
- Which one matters more depends on the cost of each mistake: missing a real cancer case is usually far worse than one unnecessary follow-up test — so cancer screening is tuned to favor recall over precision.

## From words to math

| Plain English | Symbol | Formula |
|---|---|---|
| "Of everyone I flagged positive, how many really were?" | Precision | `TP / (TP + FP)` |
| "Of everyone who really was positive, how many did I catch?" | Recall | `TP / (TP + FN)` |

```
Precision = TP / (TP + FP)     ← denominator = everything I CALLED positive
                                     (asks: how trustworthy are my positive calls?)

Recall    = TP / (TP + FN)     ← denominator = everything that IS positive
                                     (asks: how much of the real thing did I find?)
```

`TP` (true positive), `FP` (false positive), and `FN` (false negative) are counts you get by comparing predictions to actual outcomes — the next lesson lays out exactly where each of these four counts comes from, side by side, in one grid.

**Check yourself:** A spam filter flags 50 emails as spam; 40 of those really are spam, and it misses 10 real spam emails that landed in the inbox. What are its precision and recall?

**Next:** [10.3 — The Confusion Matrix](03-the-confusion-matrix.md)
