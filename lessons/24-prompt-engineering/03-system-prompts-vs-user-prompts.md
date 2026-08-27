# 24.3 — System Prompts vs. User Prompts

**One-sentence idea:** a system prompt is instructions/context set once and left in place for the whole conversation, while user prompts are the back-and-forth messages that change every turn — and changing the system prompt changes how the model behaves across everything that follows.

**Builds on:** [24.2 — Few-Shot Examples](02-few-shot-examples.md)

## The picture

```
   ┌─────────────────────────────────────────────────────┐
   │  SYSTEM PROMPT  — set once, persists the whole time  │
   │  "You are a blunt code reviewer. Never say           │
   │   'great code!'. Always list bugs first."            │
   └─────────────────────────────────────────────────────┘
                          │
          conditions every single turn below
                          │
      ┌───────────────────┼───────────────────┐
      ▼                   ▼                   ▼
   USER turn 1         USER turn 2         USER turn 3
   "review my          "here's another     "what about
    function"           file"               this one?"
      │                   │                   │
      ▼                   ▼                   ▼
   reply shaped        reply shaped        reply shaped
   by the SAME         by the SAME         by the SAME
   system prompt        system prompt       system prompt
```

## The everyday version

- Think of the system prompt as the job description you hand someone on their first day: "you're the blunt code reviewer, here are the rules." You say it once.
- User prompts are what happens every day after that — a new file to review, a new question. Nobody re-reads the job description out loud each morning, but it's still shaping every answer.
- Practically, "the conversation" the model sees is really: system prompt + all prior turns + the newest user message, every single time — but only the user-visible part changes turn to turn. The system prompt is the one constant.
- Because it's re-read on every turn, a persistent instruction only needs to be said once in the system prompt, instead of repeated in every user message.

## Concrete before/after

**Before — no system prompt, just a user message each time:**

```
User: "Review this function: def add(a,b): return a+b"
Model: "This looks good! It's a simple, correct addition function."
```

**After — system prompt set once, at the start of the conversation:**

```
System: "You are a blunt code reviewer. Never say 'great code!' or use
         filler praise. Always list bugs first, even if there are none —
         say 'no bugs found' explicitly."

User: "Review this function: def add(a,b): return a+b"
Model: "No bugs found. Missing type hints and a docstring."
```

Same user message, same underlying model, same weights. The only thing that changed is the persistent conditioning text sitting in front of every turn — exactly the lever described in [24.1 — What a Prompt Actually Controls](01-what-a-prompt-actually-controls.md). Every later turn in that second conversation ("review this one too") inherits the blunt, bugs-first behavior automatically, because the system prompt never leaves.

## From words to math

Extending the conditioning notation from the last two lessons — a system prompt `S` stays fixed while the user turns `u₁, u₂, u₃, …` accumulate:

```
turn 1 reply  ~  P(next token | S, u₁)
turn 2 reply  ~  P(next token | S, u₁, reply₁, u₂)
turn 3 reply  ~  P(next token | S, u₁, reply₁, u₂, reply₂, u₃)
```

`S` appears in every single one of those conditions, unchanged. That's the entire mechanical difference between "system" and "user": everything else in the conversation grows turn by turn, but `S` is set once and carried forward into every later probability the model computes.

**Check yourself:** If you want a chatbot to always respond in formal English, no matter what the user asks across a 20-turn conversation, should that instruction go in the system prompt or be repeated in every user message — and why does it only need to be said once either way?

**Next:** Module 24 complete. Continue to Module 25 — RAG (see [00-course-map.md](../00-course-map.md); not yet rewritten in this format).
