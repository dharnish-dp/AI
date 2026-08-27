# 28.3 — How to Pick One (or None)

**One-sentence idea:** use a chain when the steps are known and fixed, use an agent when the task genuinely needs the model to decide what to do next, and use neither when a single API call already does the job.

**Builds on:** [28.2 — Chains vs. Agents](02-chains-vs-agents.md)

## The picture

```
   Do you already know the exact         NO
   sequence of steps needed?  ───────────────────▶  does the task need the
          │                                          model to decide what to
          │ YES                                       do next, and how many
          ▼                                           steps that takes?
   Is it more than one step                                │
   (retrieve + prompt + parse,                    YES ─────┴───── NO
   etc.)?                                          │              │
      │           │                                ▼              ▼
      │ NO        │ YES                          AGENT      (rethink — a task
      ▼           ▼                                          with no fixed path
   RAW API      CHAIN                                        AND no need for
     CALL                                                     dynamic choice is
                                                               unusual; look again)
```

## The everyday version

- **Plain API call — when the task is one step.** "Summarize this paragraph" or "classify this email as spam or not" is one prompt, one response. Wrapping it in a framework's chain object adds objects, imports, and a layer to debug — for zero benefit, since there was never more than one step to wire together.
- **Chain — when you already know the recipe.** A support-ticket triage pipeline that always does: read ticket → retrieve similar past tickets → build one prompt with that context → call the LLM → extract a category. That order never changes. A chain makes each of those fixed steps a labeled, swappable piece instead of one long function — genuinely useful when there's more than one step to wire, but pointless with only one.
- **Agent — when the path can't be known in advance.** "Investigate why this customer's order is delayed" might need: check order status, maybe check shipping carrier, maybe check warehouse inventory, maybe none of those if the first check already answers it. The number and order of steps depends on what each step reveals — that's a genuine agent problem, not a fixed recipe.

## Why "chain when possible" is the safer default

- **Reliability:** a chain runs the same path every time, so if it works on your test cases, it will keep working the same way in production. An agent can take a different path on a case that looks similar but isn't — the flexibility that makes agents powerful is the same thing that makes them less predictable.
- **Debuggability:** when a chain misbehaves, you know exactly which of the N fixed steps to inspect. When an agent misbehaves, you first have to reconstruct *which path it took this time* before you can even start debugging — this is the same overfitting-style trade-off as [5.3](../05-how-machines-learn/03-overfitting-vs-underfitting.md): more flexibility can mean worse behavior on cases you didn't foresee.
- **Cost and latency:** an agent loop can call the model multiple times per request, each one a chance to go slightly wrong or take longer; a chain's step count is fixed and known ahead of time.
- This is why real systems reach for an agent only once a chain has actually failed to fit — not by default, just because agents sound more advanced.

## From words to the decision

| Situation | Use |
|---|---|
| One prompt, one response, no retrieval or tools | **Raw API call** — a framework adds overhead with nothing to save you |
| Multiple fixed steps (retrieve → prompt → parse), same order every time | **Chain** |
| The steps or their order genuinely depend on what earlier steps discover | **Agent** |
| A chain keeps needing "if this, then do X instead" patches | Signal to reconsider — you may actually have an agent problem, not a chain with bugs |
| An agent is being used for a task that always does the same 3 steps | Signal to downgrade — you're paying agent-level unpredictability for chain-level needs |

**Check yourself:** A team built an agent to answer "what's our return policy?" — one lookup in a fixed FAQ document, one answer, every time. What should replace it, and why?

**Next:** Module 28 complete. Continue to Module 29 — Data Pipelines (see [00-course-map.md](../00-course-map.md); not yet rewritten in this format).
