# 22.3 — Prompts vs. Completions

**One-sentence idea:** the prompt is everything you feed the model, and the completion is everything it generates by repeatedly predicting the next token given the prompt plus whatever it has already generated.

**Builds on:** [22.2 — Tokens](02-tokens.md)

## The picture

```
   PROMPT  (you control every token of this)
   ────────────────────────────────────────────────
   "Write a two-line poem about the moon."
          │
          ▼
   ┌─────────────────────────┐
   │  predict next token,     │  ◀── the loop from lesson 22.1:
   │  append it, repeat       │      frozen model, one token at a time
   └─────────────────────────┘
          │
          ▼
   COMPLETION  (the model generates this, token by token)
   ────────────────────────────────────────────────
   "Silver"  →  "Silver light"  →  "Silver light spills"  →  ...

   at every step, the model conditions on:
   [ your whole prompt ]  +  [ every completion token generated SO FAR ]
```

## The everyday version

- Think of the prompt as the question you ask a very literal-minded expert, and the completion as their entire answer — you don't get to edit or steer the answer mid-sentence, you only control what you asked.
- The prompt is the one part of the interaction that's entirely yours: your instructions, your question, any examples you include, any documents you paste in.
- The completion is the model's output, built up **one token at a time** — and this is the key mechanical detail: each new token is predicted using the prompt *and* every completion token generated so far. The model is, in a real sense, reading its own answer-in-progress before deciding what to say next.
- This is exactly the loop from [lesson 22.1](01-what-actually-happens-when-you-call-an-llm-api.md) — "predict one next token, append it, repeat" — just given a name for each side of it: the part you wrote is the **prompt**, the part it wrote is the **completion**.

## Why "conditions on its own output" matters

- If the model generates a mistake early in the completion — a wrong fact, an awkward turn of phrase — everything generated *after* that point is predicted with that mistake sitting in the context, so errors tend to compound rather than self-correct.
- This is also why giving the model room to "think through" a problem in the completion before stating a final answer tends to help: earlier completion tokens become part of the context that later tokens condition on, the same way a person talking through a problem out loud can use their own words so far to reach a better conclusion.
- In a multi-turn chat, each new message you send becomes part of a *growing* prompt — the model re-reads the entire conversation history every single time, because inference has no memory between calls (as established in [lesson 22.1](01-what-actually-happens-when-you-call-an-llm-api.md)).

## From words to the API

```
request:
  { "messages": [
      {"role": "user", "content": "Write a two-line poem about the moon."}
    ] }
                    ↑ this whole "messages" list is the PROMPT

response:
  { "content": [
      {"text": "Silver light spills across the sleeping sea,\nA quiet watcher, always company."}
    ] }
                    ↑ this generated text is the COMPLETION
```

| Plain English | Term | Who controls it |
|---|---|---|
| what you send in | **prompt** | you — every token is yours |
| what comes back | **completion** | the model — generated token by token, conditioned on the prompt + itself so far |
| a follow-up message | next turn's prompt | grows to include the previous completion, since there's no memory between calls |

**Check yourself:** In a multi-turn chat, is the assistant's previous reply part of the prompt or the completion on the *next* API call — and why does that matter for how much you're charged?

**Next:** Module 22 complete. Continue to Module 23 — Vector Databases (see [00-course-map.md](../00-course-map.md); not yet rewritten in this format).
