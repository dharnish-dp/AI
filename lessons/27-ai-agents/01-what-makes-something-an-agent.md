# 27.1 — What Makes Something an "Agent" and Not Just a Chatbot

**One-sentence idea:** a plain LLM call answers once and stops, but an agent runs a loop that can take several actions, look at what happened, and decide what to do next before it ever gives you a final answer.

**Builds on:** [26.3 — LoRA](../26-finetuning-llms/03-lora.md)

## The picture

```
PLAIN CHATBOT CALL                          AGENT
─────────────────────                       ─────────────────────────────────

  "What's 15% of $84?"                        "Book me the cheapest flight
        │                                       from Austin to Denver next
        ▼                                       Friday and email me the
  ┌──────────────┐                              confirmation."
  │  one pass    │                                    │
  │  through the │                                    ▼
  │  model       │                          ┌───────────────────────┐
  └──────────────┘                          │ think: "I need flight │
        │                                   │ prices first"         │
        ▼                                   └───────────────────────┘
     "$12.60"                                          │
                                                        ▼
   done. no actions taken,                    act: call search_flights(...)
   no world touched, no                                │
   looking anything up.                                ▼
                                              observe: [list of flights]
                                                        │
                                                        ▼
                                              think: "cheapest is $210,
                                              now book it"
                                                        │
                                                        ▼
                                              act: call book_flight(...)
                                                        │
                                                        ▼
                                              observe: "confirmed, #A82F"
                                                        │
                                                        ▼
                                              think: "now send the email"
                                                        │
                                                        ▼
                                              act: call send_email(...)
                                                        │
                                                        ▼
                                              observe: "sent"
                                                        │
                                                        ▼
                                              final answer: "Booked and
                                              emailed — confirmation A82F."
```

## The everyday version

- A chatbot is like asking a knowledgeable friend a question over text: they read your message, type a reply, and that's the whole interaction.
- An agent is like handing that same friend a task and your car keys: "go get groceries for the recipe." They have to plan a route, drive to the store, look at the shelf, notice the store is out of basil, decide to check a second store, and only come back once the actual task is done — not just once they've said something about it.
- The defining feature isn't that an agent is a "smarter" model. It is the exact same kind of model you already met in [22.1](../22-llm-apis/01-what-actually-happens-when-you-call-an-llm-api.md) — still just predicting one token at a time. What changed is what surrounds it: code that lets it take an action, see the result, and go around again before answering.
- Without that surrounding loop, even the best model in the world can only ever produce text. It can describe a plan to book a flight; it cannot, on its own, actually book one.

## Why this needs more than one inference call

- A single inference call, as defined in [1.4 — Training vs. Inference](../01-ml-mindset/04-training-vs-inference.md), takes one input and produces one output. The knobs (`θ*`) are frozen, and the model just runs `f(x; θ*)` once.
- Some tasks — answering a fact, summarizing a paragraph — genuinely fit into one such call.
- Other tasks can't, because the information needed to finish doesn't exist yet at the start. You don't know flight prices until you look; you don't know if a store has basil until you check. The model needs to *do something*, see what comes back, and only then decide the next step.
- An agent is the architecture that makes that possible: the same frozen model, called for inference **repeatedly**, with the results of its own earlier actions fed back in as new input each time.

## From words to the mechanism

```
state:  task, and a growing log of "what has happened so far"

loop:
    call the model on (task + log so far)
    if the model's output is "I'm done, here's the answer":
        return that answer, STOP
    else:
        the output names an action to take
        run that action for real (outside the model)
        append the action and its result to the log
        go back to the top of the loop
```

Every "step" in this loop is still an ordinary inference call, in the exact sense from [1.4](../01-ml-mindset/04-training-vs-inference.md) — same frozen weights, same one-shot `f(x; θ*)`. The only thing that makes the whole system an "agent" is that the outer loop keeps calling that function again with an updated `x` (task plus growing log), instead of calling it once and stopping.

**Check yourself:** A model is asked "translate this sentence into French" and answers directly with no lookups or side effects. Is that call alone an agent, or a plain inference call — and what would have to change to make it part of an agent?

**Next:** [27.2 — Tools and Function Calling](02-tools-and-function-calling.md)
