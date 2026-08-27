# 29.1 — What a Data Pipeline Actually Does

**One-sentence idea:** a data pipeline is the automated, repeatable process that turns scattered raw data into the clean matrix a training loop can actually consume.

**Builds on:** [28.3 — How to Pick One (or None)](../28-ai-application-frameworks/03-how-to-pick-one-or-none.md)

## The picture

```
   RAW DATA, scattered                                    TRAINING LOOP
   ─────────────────────                                  ─────────────
   database table    ─┐
   log files          ─┤
   third-party API    ─┼──▶  [ THE PIPELINE ]  ──▶   X (matrix, rows × columns)
   spreadsheet exports─┤        collect               each row = one example
   event stream        ─┘        clean                each column = one feature
                                 reshape
                                 write out

   run it once by hand → a script
   run it the same way, every day, without a human → a pipeline
```

## The everyday version

- Imagine a restaurant that wants to track "revenue per dish" every night.
- The raw ingredients are scattered: the register logs sales, a spreadsheet lists menu prices, a delivery app has its own separate order log.
- Someone has to pull all three together, fix the messy parts (a dish renamed halfway through the month, a missing price, a delivery order logged in a different currency), and produce one clean table: `[dish, date, revenue]`.
- Doing that by hand once is a report. Doing it automatically, the same way, every single night — that is a pipeline.
- A model is just a function waiting for a matrix ([../01-ml-mindset/02-what-is-a-model.md](../01-ml-mindset/02-what-is-a-model.md)); the pipeline's whole job is to manufacture that matrix, reliably, without a human re-doing the work by hand each time.

## Why "reliably and repeatedly" is the hard part

- Anyone can clean a dataset once, in a notebook, by staring at it.
- Production is different: the same cleaning steps must run again tomorrow, on data nobody has looked at yet, without a human checking it first.
- That requirement is what turns "some pandas code" into "a pipeline":
  - **Automated** — no human runs each step by hand.
  - **Repeatable** — the same raw input always produces the same matrix.
  - **Monitored** — if the raw data changes shape or goes missing, something notices, instead of silently feeding the model garbage.
- The matrix a pipeline produces is exactly the `X` from [../02-vectors-and-matrices/02-what-is-a-matrix.md](../02-vectors-and-matrices/02-what-is-a-matrix.md) — one row per example, same columns for every row. The pipeline's entire output is judged by whether that shape is correct and consistent, run after run.

## From words to math

The pipeline sits between "the world" and "the training loop," and its one contract is the shape it hands off:

```
   world's raw records          pipeline's job                 training loop expects
   ─────────────────────        ───────────────                ──────────────────────
   rows of inconsistent    →    produce X ∈ ℝ^(m×n)        →   X, with m examples,
   shape, format, units          m examples, n features         n features, every run
```

Everything downstream — the loop in [../05-how-machines-learn/01-what-training-actually-does.md](../05-how-machines-learn/01-what-training-actually-does.md) — assumes `X` already has this consistent shape. If the pipeline breaks that contract even once (a missing column, a shifted unit), training either crashes or, worse, trains successfully on garbage.

**Check yourself:** A junior engineer writes a Python script that cleans last month's sales data once, by hand, and emails the result to the team. Is that a data pipeline? What is it missing?

**Next:** [29.2 — Extract, Transform, Load](02-extract-transform-load.md)
