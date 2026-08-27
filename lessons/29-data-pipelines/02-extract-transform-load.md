# 29.2 — Extract, Transform, Load

**One-sentence idea:** every data pipeline breaks into three stages — pull the raw data out, clean and reshape it, then write the finished matrix somewhere the training loop can read it.

**Builds on:** [29.1 — What a Data Pipeline Actually Does](01-what-a-data-pipeline-actually-does.md)

## The picture

```
   EXTRACT                    TRANSFORM                    LOAD
   ───────                    ─────────                    ────
   pull raw records      →    clean + engineer        →    write the finished
   from wherever they          features from raw            matrix somewhere
   live                        columns                      the training loop
                                                             can read it

   [ DB table ]  ─┐
   [ log files ]  ─┼──▶  drop dupes, fix types,  ──▶  [ X, y ] saved to
   [ API calls ]  ─┘     fill gaps, build features       disk / warehouse / store

     "get the data"      "make it usable"           "hand it off"
```

## The everyday version

- Think of doing laundry:
  - **Extract** — gather the dirty clothes from every room into one basket. You're not cleaning anything yet, just collecting it from wherever it was scattered.
  - **Transform** — sort, wash, dry, fold. This is where the actual work happens: fixing what's wrong, turning "a pile of clothes" into "usable clothes."
  - **Load** — put the folded clothes away in the closet, in the right drawers, so anyone can grab what they need later.
- ETL is the same three moves applied to data instead of laundry.
- The order matters: you cannot clean data you haven't pulled yet, and you cannot hand off data you haven't cleaned.

## Extract

- Pull raw records from wherever they actually live: a production database, log files, a third-party API, spreadsheet exports.
- Nothing is fixed or reshaped here — extract is purely "get a copy of the raw thing out."
- Common headaches live here too: an API that rate-limits you, a database table that's still being written to while you read it, files that arrive late.

## Transform

- This is where cleaning and feature engineering happen — the same feature-building ideas introduced in [../11-feature-engineering/01-what-a-feature-is.md](../11-feature-engineering/01-what-a-feature-is.md).
- Typical transform steps:
  - Drop duplicate records.
  - Fix or standardize data types (a date stored as text, a number stored with a currency symbol).
  - Fill in or flag missing values.
  - Turn raw columns into the actual features the model will use (e.g., turning a raw timestamp into "day of week").
- The output of transform is exactly the matrix shape from [../02-vectors-and-matrices/02-what-is-a-matrix.md](../02-vectors-and-matrices/02-what-is-a-matrix.md) — every row an example, every row with the same columns.

## Load

- Write the finished matrix somewhere the training loop can actually read it — a file, a database table, a feature store.
- Load is not "clean up loose ends" — it's a deliberate handoff point. Anything downstream (training, evaluation) reads from here, not from the raw sources.
- Because it's a fixed handoff point, load is also where you can add a check: "does this output have the shape and columns we expect before anything downstream touches it?"

## From words to math

| Stage | Input | Output | What actually changes |
|---|---|---|---|
| Extract | raw sources (DB, logs, API) | raw records, as-is | location only — nothing is fixed yet |
| Transform | raw records | cleaned rows with features | values and shape — this is the real work |
| Load | cleaned rows | `X` (and `y`, if labels exist) written to a store | nothing changes — just placed where training can find it |

```
   sources  ──Extract──▶  raw table  ──Transform──▶  X, y  ──Load──▶  storage
                                                                       (training reads from here)
```

**Check yourself:** A pipeline reads sales data from a database, immediately writes it unchanged to a new file, and stops. Which ETL stage or stages did it actually perform, and which one is completely missing?

**Next:** [29.3 — Batch vs. Streaming](03-batch-vs-streaming.md)
