# 22.2 — Tokens

**One-sentence idea:** before the model ever sees your text, it gets chopped into small chunks called tokens — and every token in and out is what you're actually billed for.

**Builds on:** [22.1 — What Actually Happens When You Call an LLM API](01-what-actually-happens-when-you-call-an-llm-api.md)

## The picture

```
   "unbelievable pricing"
          │  tokenizer splits it up — not by word, not by letter
          ▼
   [ "un" | "believ" | "able" | " pricing" ]
        1       2         3         4          ← 4 tokens, one short word "un" is its own chunk

   "cat"
          │
          ▼
   [ "cat" ]
        1                                       ← 1 token, one common short word stays whole

   you are billed per token, on BOTH sides:

   input tokens  ────▶  [ frozen transformer ]  ────▶  output tokens
   (what you sent)                                      (what it generated)
   charged at one rate                                  charged at a higher rate
```

## The everyday version

- Think of tokens like the little tiles in a word-tile game: sometimes a tile is a whole common word ("cat"), sometimes a word gets split across a few tiles ("un" + "believ" + "able") because that combination wasn't common enough to earn its own tile.
- Rough rule of thumb for English: **1 token ≈ 4 characters ≈ ¾ of a word.** A 100-word paragraph is roughly 130-150 tokens — never assume 1 token = 1 word.
- Tokens aren't arbitrary — they come from a fixed vocabulary the model was trained with (this is the same idea as turning words into IDs before they ever become vectors, from [lesson 21.1](../21-embeddings/01-turning-words-into-vectors.md)). Tokenization is the step that happens *before* that: raw text → token chunks → token IDs → then those IDs get looked up as vectors.
- Common English words are usually one token. Rare words, typos, made-up words, and most non-English text get split into more, smaller pieces — which quietly costs more than the same idea expressed in plain, common English.

## Why this is what you pay for

- Every API response reports exactly how many tokens were used, e.g. `input_tokens: 4, output_tokens: 38` — that's a direct token count, not an estimate.
- Providers price input and output tokens **differently**, and output tokens usually cost several times more than input tokens — because the model in lesson [22.1](01-what-actually-happens-when-you-call-an-llm-api.md) has to run one full pass through the transformer *per output token*, one at a time, while your input is processed once, all together.
- Cost formula, directly from token counts:

```
cost = (input_tokens / 1,000,000) × price_per_million_in
     + (output_tokens / 1,000,000) × price_per_million_out
```

- A short system instruction repeated on every request, a long pasted document, a chatty multi-paragraph answer — all of these are just token counts, and token counts are just money and time.

## From words to the API

```
request:
  { "messages": [ {"role": "user", "content": "unbelievable pricing"} ] }

response:
  { "content": [ {"text": "..."} ],
    "usage": { "input_tokens": 4, "output_tokens": 61 } }
```

| Plain English | Field | Meaning |
|---|---|---|
| how many chunks your input broke into | `usage.input_tokens` | counted, not estimated — this is what got charged at the input rate |
| how many chunks the model generated | `usage.output_tokens` | counted per generated token, charged at the (usually higher) output rate |
| total dollar cost | *(computed)* | `(input_tokens/1e6)×price_in + (output_tokens/1e6)×price_out` |

**Check yourself:** Why does asking a model to write a 500-word essay cost noticeably more than asking it to classify a sentence as "positive" or "negative," even if the *input* prompt is roughly the same length in both cases?

**Next:** [22.3 — Prompts vs. Completions](03-prompts-vs-completions.md)
