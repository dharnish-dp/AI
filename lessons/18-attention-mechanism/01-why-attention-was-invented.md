# 18.1 — Why Attention Was Invented

**One-sentence idea:** instead of forcing a model to compress everything it has seen into one running summary, attention lets it look back and directly re-examine any earlier piece of information whenever it needs to.

**Builds on:** [17.4 — LSTM Gates](../17-rnns-and-lstms/04-lstm-gates.md)

## The picture

```
   RNN / LSTM — everything squeezed through ONE bottleneck

   "The"→"animal"→"didn't"→"cross"→"the"→"street"→"because"→"it"
     │      │         │        │      │      │         │       │
     ▼      ▼         ▼        ▼      ▼      ▼         ▼       ▼
    [h1]→ [h2]  →   [h3]  →  [h4]  → [h5] → [h6]  →  [h7]  → [h8]
                                                                │
                                     one hidden state must carry
                                     "animal" all the way to "it"
                                     through 6 intermediate updates
                                     — the signal can fade out


   ATTENTION — direct lookup, no relay race

   "The"  "animal"  "didn't" "cross" "the" "street" "because"  "it"
     │       │          │       │      │      │         │        │
     └───────┴──────────┴───────┴──────┴──────┴─────────┴────────┘
                                   ▲
                    "it" looks directly at EVERY earlier word at once
                    and pulls most strongly from "animal" — 7 words
                    away costs exactly the same as 1 word away
```

## The everyday version

- Picture reading a novel and being asked, on page 400, "who was the person introduced on page 12?"
- The RNN way: you'd have to have carried a mental running summary through all 388 pages in between, hoping the detail about that person never got overwritten or diluted along the way.
- The attention way: you just flip back to page 12 and look. Distance doesn't cost you anything — you go straight to the source.
- That is the entire motivation for attention: give the model the second option instead of forcing the first.

- Recall from [17.4](../17-rnns-and-lstms/04-lstm-gates.md) that even LSTMs, with their gates for deciding what to keep and forget, still pass information through one hidden state, one step at a time. The gates make that relay *better*, but it is still a relay — a single vector standing in for the whole past.
- Attention removes the relay entirely for the purpose of *looking up* old information. The model keeps a copy of every earlier position around, and instead of relying on a compressed summary, it directly scores "how relevant is each earlier position to what I need right now?"

## Why the bottleneck actually hurts

- A hidden state in an LSTM is a fixed-size vector — say, 512 numbers — no matter how long the sentence is.
- A 5-word sentence and a 5,000-word document both have to squeeze everything relevant into that same 512 numbers by the time the model reaches the end.
- The longer the sequence, the more information is competing to be represented in the same fixed amount of space, and older details are the ones most likely to get crowded out.
- This is exactly the "it → animal, 9 tokens earlier" example: by the time the LSTM reaches "it," the hidden state has been overwritten by 9 more updates since it last touched "animal." The connection has to survive that entire chain.

## From words to math

The core difference, stated as a lookup path length:

```
 mechanism      path length from position i to position j        cost of long distance
 ────────────────────────────────────────────────────────────────────────────────────
 RNN / LSTM      |i − j|  sequential hidden-state updates          grows with distance
 attention       1  direct comparison, regardless of |i − j|       constant, any distance
```

Attention doesn't change *what* a model is trying to do — predict the next word, classify a sentence, translate a phrase — it changes *how far information has to travel* to reach the place it's needed. The next lesson builds the actual mechanism that does this lookup: comparing a "query" against a "key" for every earlier position.

**Check yourself:** In the sentence "The trophy didn't fit in the suitcase because it was too small," why might a model need "it" to connect back to "trophy" specifically, and why would that connection be harder for an RNN to preserve than for attention?

**Next:** [18.2 — Query, Key, Value](02-query-key-value.md)
