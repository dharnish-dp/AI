# 28.2 — Chains vs. Agents

**One-sentence idea:** a chain is a fixed sequence of steps you decide in advance, while an agent lets the model decide, at each step, what to do next.

**Builds on:** [28.1 — Why These Frameworks Exist](01-why-these-frameworks-exist.md)

## The picture

```
   CHAIN — a straight line you drew                AGENT — a loop the model steers

   retrieve  ──▶  build prompt  ──▶  call LLM       ┌──────────────────────────┐
                                          │          │   think: what next?     │◀──┐
                                          ▼          └────────────┬─────────────┘   │
                                    parse output                  ▼                 │
                                                        ┌────────────────────┐       │
   step 1 ALWAYS leads to step 2,                       │ call a tool, OR     │       │
   which ALWAYS leads to step 3.                        │ answer, OR          │──────┘
   Same path, every single run.                         │ ask another question│
                                                        └──────────┬──────────┘
                                                                    │ (repeat until "done")
                                                                    ▼
                                                              final answer

                                                   path length and order are NOT fixed —
                                                   the model chooses them run to run
```

## The everyday version

- **A chain is a recipe.** Preheat oven, mix batter, pour into pan, bake 30 minutes, cool. Every time you follow it, the steps happen in the same order. You wrote the recipe; the cook just executes it. This is the same "you write the rule" idea from [1.1](../01-ml-mindset/01-programming-vs-ml.md) — a chain is ordinary deterministic code, just built out of framework pieces instead of raw ones.
- **An agent is a chef improvising.** Given a goal ("make dinner for four, one guest is allergic to nuts") and a kitchen full of tools, the chef decides *at each moment* what to do next — check the fridge, taste the sauce, decide it needs more salt, check again. No fixed recipe; the next step depends on what happened at the last one. This is exactly the agent loop from [27.3](../27-ai-agents/03-the-agent-loop.md): observe, decide, act, repeat.
- The difference isn't about complexity of the *task* — it's about who decides the *order of steps*: you, in advance (chain), or the model, on the fly (agent).

## Same building blocks, different wiring

- Both a chain and an agent can use a retriever, a prompt template, and an LLM call — the pieces from [28.1](01-why-these-frameworks-exist.md) are shared.
- A **RAG chain** (retrieve → build prompt → call LLM → parse) always takes that exact path, in that exact order, for every question.
- A **RAG agent** might retrieve, look at what came back, decide it's not enough, retrieve *again* with a different query, and only then answer — a different number of steps depending on the question.
- The framework code even looks similar (`prompt | llm | parser` vs. an `AgentExecutor` loop) — the real distinction is: does the sequence of steps ever change from run to run?

## From words to the decision

| Question to ask | If "fixed steps, always" | If "model decides each step" |
|---|---|---|
| Is the sequence of operations | **Chain** — same path every run | **Agent** — path varies with input |
| How predictable is the output path | High — you can trace it before running | Lower — depends on the model's choices mid-run |
| Who decides "what's next" | You, when you write the chain | The model, when it runs |
| Analogy | A recipe | A chef improvising |

**Check yourself:** A pipeline always does: retrieve top-5 chunks → build one prompt → call the LLM once → return the answer, no matter the question. Is that a chain or an agent, and what single property of the pipeline tells you so?

**Next:** [28.3 — How to Pick One (or None)](03-how-to-pick-one-or-none.md)
