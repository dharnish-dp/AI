# 31.3 — Serving Infrastructure Basics

**One-sentence idea:** a serving system's basic shape is always the same — a request comes in, gets routed to a running copy of the model, that copy does inference, and a response goes back out.

**Builds on:** [31.2 — Batch vs. Real-Time Inference](02-batch-vs-real-time-inference.md)

## The picture

```
                          ┌─────────────────┐
   request  ─────────────▶│    router /     │
   (a new x)               │  load balancer  │
                          └────────┬────────┘
                                   │  sends this request to
                                   │  ONE of the copies below
                    ┌──────────────┼──────────────┐
                    ▼              ▼              ▼
             ┌────────────┐ ┌────────────┐ ┌────────────┐
             │  copy 1    │ │  copy 2    │ │  copy 3    │   ◀── identical
             │  of model  │ │  of model  │ │  of model  │       running copies
             │  (θ* fixed)│ │  (θ* fixed)│ │  (θ* fixed)│       of the SAME model
             └─────┬──────┘ └─────┬──────┘ └─────┬──────┘
                   │              │              │
                   ▼              ▼              ▼
              runs f(x; θ*)  runs f(x; θ*)  runs f(x; θ*)
                   │              │              │
                    └──────────────┴──────────────┘
                                   │
                                   ▼
                             response  (ŷ) sent back
```

## The everyday version

- Think of a bank with one teller window versus five teller windows.
- With one window, customers form a single line, and everyone waits behind whoever is currently being served — if the line gets long, everyone's wait grows.
- With five windows, a router (the "please form a line, next available teller" sign) sends each new customer to whichever teller is free, so five customers can be helped at the same time instead of one at a time.
- Each teller knows the exact same procedures — they're identical, interchangeable copies of "how to help a customer." Serving a model works the same way: each copy is running the exact same trained model, so it doesn't matter which one answers any given request.

## Why run multiple copies at all

- One copy of the model can only work on one request at a time (or a limited few, depending on hardware).
- If requests arrive faster than one copy can finish them, they start piling up and waiting — which is exactly the kind of delay that breaks the real-time case from [31.2](02-batch-vs-real-time-inference.md), like the fraud check that has to answer in under a second.
- Running several identical copies side by side means several requests can be worked on simultaneously, so the system as a whole can handle more traffic — conceptually the same idea as opening more teller windows, not making any single teller faster.
- This is a system-design choice, not a model-quality choice: every copy uses the identical trained `θ*` from [1.4 — Training vs. Inference](../01-ml-mindset/04-training-vs-inference.md). Adding copies changes how much traffic the system can handle, not what any single prediction says.

## From words to math

The four steps in the diagram, spelled out:

| Step | What happens | Where it lives in what you've already learned |
|---|---|---|
| 1. Request arrives | a new input `x` shows up from outside | the "one new input" from [1.4](../01-ml-mindset/04-training-vs-inference.md) |
| 2. Routing | the system picks which copy handles it | new to serving — not a modeling concern |
| 3. Inference | the chosen copy computes `ŷ = f(x; θ*)` | the exact inference step, unchanged |
| 4. Response | `ŷ` travels back to whoever asked | new to serving — delivering the answer |

Only step 3 involves the model at all. Steps 1, 2, and 4 are pure plumbing — and that plumbing is precisely what determines whether a correct, well-trained model actually manages to help anyone in time.

**Check yourself:** A serving system with a single copy of the model starts timing out during a traffic spike, even though the model's predictions are still just as accurate as before. What does adding more copies fix here, and what would it *not* fix if the model itself were making wrong predictions?

**Next:** Module 31 complete. Continue to Module 32 — ML Monitoring (see [00-course-map.md](../00-course-map.md); not yet rewritten in this format).
