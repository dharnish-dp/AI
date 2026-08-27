# 31.2 — Batch vs. Real-Time Inference

**One-sentence idea:** batch inference runs predictions on a big pile of stored inputs all at once when there's no rush, while real-time inference answers one request the instant it arrives because someone is waiting on it right now.

**Builds on:** [31.1 — Getting a Trained Model into Production](01-getting-a-trained-model-into-production.md)

## The picture

```
BATCH INFERENCE                              REAL-TIME INFERENCE
────────────────                             ────────────────────

  millions of stored inputs                    one request arrives
  (all sitting in a database)                        │
        │                                             ▼
        ▼                                      must answer THIS ONE
  ┌────────────────┐                           in milliseconds —
  │  one huge       │  ◀── runs overnight,      can't wait around for
  │  matrix multiply │      nobody is           more requests to show up
  └────────────────┘      waiting on it               │
        │                                             ▼
        ▼                                       one answer, right now
  millions of stored
  predictions, ready
  for tomorrow morning
```

## The everyday version

- **Batch is like doing a week's worth of laundry on Sunday.** You gather everything, run one big load, and by evening it's all done — nobody needed any single shirt clean the moment it went into the machine.
- **Real-time is like someone spilling coffee on their shirt five minutes before a meeting.** They need it clean *now*. Waiting until Sunday isn't an option — the whole point is speed on a single, unpredictable request.
- Same washing machine (same trained model) — completely different situation to design for.

## Concrete example: batch

- A streaming service wants to refresh "recommended for you" for every one of its 50 million users.
- Nobody is refreshing their page waiting for this exact recomputation — it can run overnight.
- So the system gathers all 50 million users' data, feeds it through the model as one enormous batched computation — exactly the "many rows at once" speedup from [2.5 — Why ML Uses Matrices](../02-vectors-and-matrices/05-why-ml-uses-matrices.md) — and stores 50 million fresh prediction lists for the morning.
- The goal here is **throughput**: total predictions produced per hour, not how fast any single one came back.

## Concrete example: real-time

- A bank's card network gets a swipe: $4,000 at 2 a.m., in a country the cardholder has never visited.
- The transaction is happening *right now*. The model has to decide "approve" or "flag as fraud" in well under a second, before the payment terminal times out.
- There is no batch to wait for — this single transaction can't sit in a queue hoping nine similar transactions show up so they can all be processed together.
- The goal here is **latency**: how fast this one answer comes back, even if it means the model runs less efficiently per-request than it would in a big batch.

## From words to math

| | Batch inference | Real-time inference |
|---|---|---|
| Input | a large stored set of `x`'s, all available up front | one `x` at a time, arriving unpredictably |
| Optimizes for | throughput (predictions/hour) | latency (milliseconds per single request) |
| Uses matrix batching from [2.5](../02-vectors-and-matrices/05-why-ml-uses-matrices.md)? | yes, heavily — that's the whole point | only if enough requests can be grouped without breaking the latency budget |
| Timing | scheduled (nightly, hourly) | on demand, the moment a request arrives |
| Example | recompute every user's recommendations overnight | approve/flag a single card swipe as it happens |
| What "too slow" looks like | the overnight job doesn't finish before morning | the user notices the delay, or a downstream system times out |

Both cases run the exact same trained `f(x; θ*)` from [1.4 — Training vs. Inference](../01-ml-mindset/04-training-vs-inference.md). What differs is entirely *when* the input shows up and *who's waiting on the answer* — and that difference drives almost every design decision in the rest of this module.

**Check yourself:** A hospital wants to flag high-risk patients from a stored list of 10,000 records once a week, and separately wants to flag a dangerous drug interaction the moment a doctor enters a new prescription. Which is batch and which is real-time, and why does the second one not have the option of waiting?

**Next:** [31.3 — Serving Infrastructure Basics](03-serving-infrastructure-basics.md)
