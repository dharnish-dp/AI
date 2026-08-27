# 29.3 — Batch vs. Streaming

**One-sentence idea:** a pipeline can run on a schedule over everything accumulated so far (batch) or process each new record the instant it arrives (streaming), and that one choice trades simplicity for freshness.

**Builds on:** [29.2 — Extract, Transform, Load](02-extract-transform-load.md)

## The picture

```
   BATCH                                    STREAMING
   ─────                                    ─────────
   midnight: run ETL on ALL of              each record: run ETL the
   today's accumulated data                 moment it arrives

   [rec][rec][rec][rec][rec]                [rec] → ETL → written
       (waits all day)                      [rec] → ETL → written
              │                             [rec] → ETL → written
              ▼                                  (continuous)
       ── ETL, once ──▶ X
                                             results trickle out
   result appears once a day,               continuously, seconds
   hours "stale" at worst                   after each record arrives
```

## The everyday version

- **Batch** is like doing all your grocery shopping once a week: efficient, predictable, but by Friday the milk you bought Monday is a few days old.
- **Streaming** is like a chef who runs to the market the moment an ingredient runs out, mid-service: always fresh, but it means keeping a person on standby every second the restaurant is open.
- Same underlying ETL from [29.2](02-extract-transform-load.md) either way — extract, transform, load. What changes is *when* it runs: on a schedule over a pile of accumulated data, or continuously, one record at a time.

## The trade-off

- **Batch**
  - Runs on a schedule (nightly, hourly) over everything that has piled up since last time.
  - Simpler to build, test, and debug — you can rerun the exact same batch and get the exact same result.
  - Higher latency: freshest possible result is always "as of the last run," which can be hours old.
  - Good fit: a nightly report, a model retrained once a week, anything where "a few hours old" is fine.
- **Streaming**
  - Processes each new record as it arrives, continuously, with no fixed schedule.
  - Near-real-time: results are seconds or less behind the raw event.
  - More complex: has to handle records arriving out of order, duplicates, and a pipeline that is never "done" for the day, only ever running.
  - Good fit: fraud detection, live recommendations, anything where an hour-old answer is already too late.

## A concrete example of each

- **Batch:** an online store recomputes "average order size per customer, last 30 days" every night at 2 a.m., using all of yesterday's completed orders. If a customer's average changes at 9 a.m., the pipeline won't reflect it until tomorrow's run — acceptable, because this feature only feeds a weekly email campaign.
- **Streaming:** a credit-card company scores each transaction for fraud the instant it's swiped. Waiting for a nightly batch would mean the fraudulent charge already went through by the time anyone looked — the whole point of the feature only holds if it runs in seconds, not hours.

## From words to math

| | Batch | Streaming |
|---|---|---|
| Trigger | schedule (e.g., every night) | each new record |
| Data scope per run | everything accumulated | one record (or a tiny window) |
| Latency | hours (until next scheduled run) | seconds |
| Build/debug complexity | lower — reruns are identical | higher — must handle order, duplicates, "always on" |
| When it's the right choice | staleness of hours is acceptable | staleness of minutes or seconds is not |

```
   batch:      [────── wait ──────][ ETL on the pile ]───▶ result, once
   streaming:  [ETL][ETL][ETL][ETL][ETL][ETL][ETL][ETL]───▶ results, continuously
```

**Check yourself:** A weather app updates its 7-day forecast once every morning, but updates "current temperature right now" continuously throughout the day. Which of those two features is batch and which is streaming, and why does that pairing make sense?

Module 29 complete. Continue to Module 30 — Experiment Tracking (see [00-course-map.md](../00-course-map.md); not yet rewritten in this format).
