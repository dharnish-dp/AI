# 27.3 — The Agent Loop — Plan, Act, Observe, Repeat

**One-sentence idea:** an agent is just this loop — think, pick a tool, call it, read the result, think again — running until the model itself decides it has enough to give a final answer instead of taking another action.

**Builds on:** [27.2 — Tools and Function Calling](02-tools-and-function-calling.md)

## The picture

```
                    ┌──────────────────────────────────────┐
                    │                                      │
                    ▼                                      │
            ┌───────────────┐                               │
            │    THINK      │  "what do I still need,       │
            │               │   given everything so far?"   │
            └───────┬───────┘                               │
                    │                                       │
        ┌───────────┴───────────┐                            │
        ▼                       ▼                            │
"I have enough —        "I need to take an action"           │
 answer now"                    │                            │
        │                       ▼                            │
        │               ┌───────────────┐                    │
        │               │  PICK A TOOL  │                    │
        │               └───────┬───────┘                    │
        │                       ▼                            │
        │               ┌───────────────┐                    │
        │               │   CALL IT     │  ◀── from 27.2:     │
        │               │  (your code   │      your code       │
        │               │   runs it)    │      actually runs   │
        │               └───────┬───────┘      it, not the model│
        │                       ▼                            │
        │               ┌───────────────┐                    │
        │               │    OBSERVE    │  result fed back    │
        │               │  the result   │  in as new context   │
        │               └───────┬───────┘                    │
        │                       │                            │
        │                       └────────────────────────────┘
        ▼
┌───────────────┐
│ FINAL ANSWER  │
└───────────────┘
```

## The everyday version

- Think of a detective solving a case: notice a clue, decide what to check next, go check it, see what turns up, and reconsider the whole picture before deciding the next move. Nobody hands the detective a fixed checklist in advance — each move depends on what the last one revealed.
- The loop has exactly four moves, repeated as many times as needed:
  - **Think** — given everything observed so far, what's still missing?
  - **Act** — pick one tool from the menu (from [27.2](02-tools-and-function-calling.md)) and generate a call to it.
  - **Observe** — your code actually runs that call and hands the real result back.
  - **Repeat** — go around again, now with one more fact in hand — or stop, if there's enough to answer.
- Nothing forces the loop to run a fixed number of times. The model itself decides, at every "think" step, whether it's done or whether it needs one more action — which is also exactly why agents can get stuck looping if a tool keeps failing in a way the model doesn't recognize as a dead end.

## Contrast with a single inference call

- [27.1](01-what-makes-something-an-agent.md) drew the line between a plain chatbot call and an agent: one is a single pass through the model, the other is this loop wrapped around repeated passes.
- Put concretely: a single inference call, as in [1.4 — Training vs. Inference](../01-ml-mindset/04-training-vs-inference.md), is `ŷ = f(x; θ*)` — one input, one output, done. The "think" step of the agent loop is *exactly this same call*, nothing more exotic.
- What makes it an agent is that after that call produces "call this tool," your code executes something in the real world, and the *next* "think" step calls `f(x'; θ*)` again — where `x'` is the original input plus everything observed since. Same frozen model, called again and again, each time with a longer `x`.
- A plain chatbot call never has an "observe" step, because it never takes an action to observe the result of. It goes straight from one think-shaped call to a final answer.

## From words to the mechanism

```
log = [ the original task ]

loop:
    response = call_model(task + log)        ← ordinary inference, per 1.4

    if response says "final answer":
        return response.answer
        STOP

    else:  # response says "call tool T with arguments A"
        result = actually_run(T, A)           ← your code, per 27.2 —
                                                 the model never runs this itself
        log.append( (T, A, result) )          ← the loop's only memory:
                                                 everything appended so far
        go back to loop top
```

The entire mechanism is: the "log" is the only thing that changes between iterations, and it only ever grows. Every call to the model sees a longer log than the call before it — which is also why long-running agents can run into the same context-window limits that apply to any long conversation.

**Check yourself:** At the "think" step, what two kinds of output can the model produce, and what does your code do differently in each case?

**Next:** Module 27 complete. Continue to Module 28 — AI Application Frameworks (see [00-course-map.md](../00-course-map.md); not yet rewritten in this format).
