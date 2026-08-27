# 22.1 — What Actually Happens When You Call an LLM API

**One-sentence idea:** calling an LLM API means sending text to a pretrained, frozen model that predicts one next token at a time and hands you back whatever it generated.

**Builds on:** [21.3 — How Embeddings Get Learned](../21-embeddings/03-how-embeddings-get-learned.md)

## The picture

```
   "Explain gravity"
          │
          ▼
   ┌─────────────────┐
   │   tokenizer      │   text  →  chunks  →  numbers
   └─────────────────┘
          │
          ▼   [1joy2, 445, 91, ...]   (token IDs)
   ┌─────────────────────────────────────────┐
   │   pretrained transformer (frozen θ*)     │   ← this is INFERENCE,
   │   stack of transformer blocks             │     not training
   └─────────────────────────────────────────┘
          │
          ▼
   probability distribution over "what token comes next?"
   P(token | everything so far)
     "Gravity"  0.41
     "Objects"  0.22
     "In"       0.09
     ...
          │
          ▼   sample one token  →  append it  →  feed the whole thing back in
          │
          ▼  (repeat, one token at a time, until a stop condition)
   "Gravity is the force that pulls objects toward each other..."
```

## The everyday version

- Imagine texting a friend who finishes your sentences one word at a time, purely from habit — never thinking ahead about the whole reply, just "given everything typed so far, what word is most natural next?"
- An LLM API call is the same loop, run by a machine, over and over, extremely fast.
- You send text in. The service:
  - **Chops your text into tokens** — small chunks, not always whole words (lesson [22.2](02-tokens.md) covers this in detail).
  - **Runs those tokens through a transformer** whose weights were fixed a long time ago during training. This is exactly [inference from lesson 1.4](../01-ml-mindset/04-training-vs-inference.md): the "knobs" (θ*) don't change, no learning happens on your request.
  - **Gets back a probability distribution** over every possible next token — the same notion of probability from [lesson 4.1](../04-probability-and-statistics/01-what-probability-measures.md): every candidate token gets a number between 0 and 1, and they all sum to 1.
  - **Samples one token** from that distribution (sometimes just picking the most likely one, sometimes with some randomness mixed in).
  - **Appends that token to the sequence and repeats** — the new token becomes part of "everything so far" for predicting the *next* one.
  - **Stops** when it predicts a special "end" token, hits a length limit, or you told it to stop at some marker.
- Nothing here is mysterious or hand-crafted per request — it's the same forward pass through the same frozen network, run once per output token.

## Why this matters practically

- Because inference never updates weights, the model can't "remember" your conversation between separate API calls unless *you* resend the earlier text yourself — there's no built-in state.
- Because the model works one token at a time, longer answers take proportionally longer to generate — there's no shortcut where the model "writes the whole answer at once."
- Because the output is a genuine probability distribution at every step, the same input can produce slightly different outputs on different calls (unless you pin the sampling to always pick the top choice).

## From words to the API

A single request/response round-trip, stripped to the essentials:

```
request:
  { "model": "claude-...",
    "messages": [ {"role": "user", "content": "Explain gravity"} ] }

                    │  tokenize → transformer forward passes (inference) →
                    │  sample tokens one at a time → stop
                    ▼
response:
  { "content": [ {"text": "Gravity is the force that pulls..."} ],
    "usage": { "input_tokens": 4, "output_tokens": 38 } }
```

| Plain English | Field | Meaning |
|---|---|---|
| what you sent in | `messages` | the tokens the frozen model conditions on |
| the model's guess-by-guess output | `content[0].text` | tokens sampled one at a time, then decoded back to text |
| how much you were charged for | `usage.input_tokens` / `output_tokens` | token counts on each side of the arrow above |

**Check yourself:** Two separate API calls, no shared memory between them — why does the model behave as if it "forgot" everything you said in the first call, unless you re-send that earlier text in the second call?

**Next:** [22.2 — Tokens](02-tokens.md)
