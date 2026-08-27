# 27.2 — Tools and Function Calling

**One-sentence idea:** an LLM can only ever generate text, so "using a tool" really means the model writes down a structured request to run something, your code actually runs it, and the result is fed back in as new text for the model to read.

**Builds on:** [27.1 — What Makes Something an "Agent" and Not Just a Chatbot](01-what-makes-something-an-agent.md)

## The picture

```
   MODEL SIDE (can only produce text)         YOUR CODE SIDE (can actually act)
   ─────────────────────────────────          ─────────────────────────────────

   "I should check the weather
    before answering."
          │
          ▼
   generates a structured request:
   ┌─────────────────────────────┐
   │ tool: get_weather            │
   │ arguments: {"city": "Denver"}│
   └─────────────────────────────┘
          │
          │   (this is still just TEXT —
          │    the model has NOT touched
          │    the internet or any API)
          ▼
   ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
          │
          ▼                                   your code reads the request,
                                                matches "get_weather" to a
                                                real function, and calls it:

                                                get_weather(city="Denver")
                                                          │
                                                          ▼
                                                 real network call happens
                                                          │
                                                          ▼
                                                 "52°F, light rain"
          ▲                                              │
          │◀─────────── fed back in as new text ─────────┘
          │
   model reads "52°F, light rain"
   as part of its context and
   continues from there
```

## The everyday version

- The model is like someone dictating instructions over the phone — they can describe exactly what they want done ("look up the weather in Denver"), in precise, structured wording, but they cannot reach through the phone and do it themselves.
- Whoever is on the other end of that phone call — your code — is the one who actually looks up the weather, and then reads the result back to the caller.
- This is why it's called "tool use" or "function calling": the model is choosing a tool from a list you gave it and filling in the arguments, the same way you'd say "use the wrench, on the bolt in the corner" — but someone else's hands do the turning.
- The words "tool use" and "function calling" describe the exact same pattern; different providers just picked different names for it.

## Why this has to be a request-and-response, not a direct action

- Recall from [22.3 — Prompts vs. Completions](../22-llm-apis/03-prompts-vs-completions.md): everything the model produces is a completion, generated one token at a time, and every completion is just text handed back to whoever called the model.
- A model cannot execute code, browse a live website, or query a database, because none of those things are "predict the next token." They are actions in the real world, and the model has no hands — only output.
- So when a model "calls a tool," what's really happening is: you told it, up front, about a menu of available actions and the exact shape of arguments each one expects. The model's completion is a piece of text formatted to match that shape — for example, structured as JSON naming the tool and its arguments.
- Your code is the part that reads that structured text, recognizes which real function it refers to, and actually runs it — a network request, a database query, a calculation, anything you've wired up.
- Whatever that real function returns then gets inserted back into the conversation as ordinary text, and the model reads it exactly like it would read anything else in its context — a message, a document, a search result.

## What a tool definition actually is

- You (the developer) decide the menu: a name for each tool, a plain-English description of what it does, and a schema for its arguments — e.g. `get_weather(city: string)`.
- The model never sees your function's code. It only sees the name, description, and argument shape you gave it — the same way a phone caller only knows "there's a wrench" without knowing how the wrench was manufactured.
- A vague or overlapping description is a real failure mode: if two tools sound alike, the model will guess wrong between them, because "guessing which tool fits" is all it can do with the text-only description it was given.

```
tool menu you provide to the model:
  search_flights(origin, destination, date)  → "search available flights"
  book_flight(flight_id)                     → "book a specific flight"
  send_email(to, subject, body)              → "send an email"

a completion that "uses a tool" is really just this shape of text:
  { "tool": "search_flights",
    "arguments": {"origin": "AUS", "destination": "DEN", "date": "2026-09-04"} }
```

**Check yourself:** If a model outputs a perfectly formatted request to call `send_email(...)`, but your code never reads that output and never actually calls the real `send_email` function, does any email get sent? Why or why not?

**Next:** [27.3 — The Agent Loop — plan, act, observe, repeat](03-the-agent-loop.md)
