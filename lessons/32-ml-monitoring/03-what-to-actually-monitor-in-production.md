# 32.3 — What to Actually Monitor in Production

**One-sentence idea:** a healthy monitoring setup tracks three things continuously over time — the inputs, the outputs, and, once real answers arrive, the actual accuracy — rather than checking any of them just once.

**Builds on:** [32.2 — Data Drift, Intuitively](02-data-drift.md)

## The picture

```
   REQUEST FLOW THROUGH A DEPLOYED MODEL, WITH MONITORING ATTACHED

   live input x ──▶ [ model ] ──▶ prediction ŷ ──▶ ... time passes ...──▶ ground truth arrives
        │                              │                                        │
        ▼                              ▼                                        ▼
   ① watch the INPUT              ② watch the OUTPUT                  ③ watch ACCURACY
   distribution of x               distribution of ŷ                  (needs the real answer)
   vs. training distribution       over time                           compare ŷ to truth,
   (= data drift, from 32.2)       (are predictions                    track over time —
                                    swinging oddly?)                   not a one-time score

   ①② available INSTANTLY, every request     ③ available LATER, only once labels exist
```

## The everyday version

- Think of three checkpoints on a factory line: what raw material comes in, what product goes out, and — once customers actually use it — whether it worked.
- **① Inputs:** are today's raw materials the same kind the factory was built to handle? This is data drift, covered in [32.2](02-data-drift.md) — checkable the instant a request arrives, no waiting required.
- **② Outputs:** is the finished-product mix changing? If a classifier used to say "not fraud" 99% of the time and now says "fraud" 40% of the time, something changed — either in the inputs, or in how the model reacts to them — even before anyone confirms which predictions were right.
- **③ Ground-truth accuracy:** did the product actually work once it reached the customer? For ML, this means comparing predictions to the real outcome — but the real outcome (whether a loan actually defaulted, whether an email really was spam) often isn't known for days, weeks, or months after the prediction was made.

## Why all three, and why "over time"

- Watching inputs alone misses **concept drift**: cases where the inputs look completely normal, but the true relationship between inputs and the right answer has changed anyway (what used to count as "not spam" starts counting as spam under a policy change, for example). Only accuracy against ground truth can catch this.
- Watching accuracy alone misses the *early warning* that drift gives you — by the time enough ground-truth labels have arrived to prove the model is wrong, it may have been making bad predictions for weeks.
- A single accuracy number, measured once at deployment, is exactly the mistake this module exists to fix: it's a snapshot, and [32.1](01-why-models-get-worse-over-time.md) is entirely about why a snapshot stops being trustworthy as time passes.
- The fix is the same for all three signals: don't measure once — plot each one, week over week, and watch the trend line rather than any single reading.

## From words to math

- Recall from [10.2](../10-model-evaluation/02-accuracy-isnt-enough.md) that a single evaluation produces numbers like precision, recall, or plain accuracy from a fixed batch of predictions versus ground truth.
- Production monitoring takes that exact same computation and repeats it on a rolling basis: `metric(week 1)`, `metric(week 2)`, `metric(week 3)`, ... — a time series of the metric, not a single value.
- A healthy model shows a roughly flat line. A meaningfully declining line — one that keeps dropping past normal week-to-week noise — is the concrete, numeric version of "the model is getting worse," the exact problem named back in [32.1](01-why-models-get-worse-over-time.md).
- Put together, the three checkpoints answer three different questions, tracked continuously: has the input distribution moved (① drift, [32.2](02-data-drift.md))? has the model's behavior shifted (② output distribution)? and is the model still actually right (③ accuracy over time, from [10.2](../10-model-evaluation/02-accuracy-isnt-enough.md))? Only having all three, plotted over time rather than checked once, tells you the full story of a model's health after it ships.

**Check yourself:** A model's input distribution looks identical to training data every single week, but its accuracy against ground truth has been slowly falling for two months. Which of the three monitoring signals caught this, and which one(s) would have missed it entirely?

**Next:** Module 32 complete. Continue to Module 33 — Distributed Training (see [00-course-map.md](../00-course-map.md); not yet rewritten in this format).
