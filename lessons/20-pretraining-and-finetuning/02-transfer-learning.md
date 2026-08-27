# 20.2 — Transfer Learning

**One-sentence idea:** starting a new task from a model's already-learned weights instead of random ones gives it a massive head start, because most of what it needs to know is already baked in.

**Builds on:** [20.1 — What Pretraining Actually Trains On](01-what-pretraining-actually-trains-on.md)

## The picture

```
   STARTING FROM SCRATCH                  STARTING FROM PRETRAINED WEIGHTS
   (random knobs)                          (already-learned knobs)

   weights: random noise                   weights: already encode
        │                                       grammar, facts, patterns
        ▼                                            │
   must learn grammar                                ▼
   must learn facts                        only needs to learn the
   must learn patterns                      NEW, narrow part on top
   must ALSO learn the task                 (the task itself)
        │                                            │
        ▼                                            ▼
   needs HUGE data +                        needs a SMALL dataset +
   HUGE compute to get anywhere             far less compute
```

## The everyday version

- Imagine two people learning to be a French-to-English translator for legal contracts.
- **Person A** doesn't speak any English or French yet. Before they can even start translating contracts, they first have to learn both languages from zero — years of work before "legal contracts" even enters the picture.
- **Person B** is already fluent in both languages from years of general reading and conversation. They just need a short course on legal vocabulary and contract conventions. Days, not years.
- Person B isn't smarter — they're **transferring** knowledge they already had (general language fluency) onto a new, narrower task (legal translation), instead of building that knowledge from nothing.
- A pretrained model is Person B. The "years of general reading" is the pretraining from [20.1](01-what-pretraining-actually-trains-on.md) — billions of words of ordinary text. The "short course" is whatever specific task comes next.

## Why this works

- Recall from [1.2 — What Is a Model](../01-ml-mindset/02-what-is-a-model.md) that every model starts as a function with **knobs** (weights), and training just means turning those knobs until the guesses stop being wrong.
- Normally those knobs start out **randomly set** — the model knows nothing about anything.
- A pretrained model's knobs are *not* random — they've already been turned, extensively, by the next-word-guessing task from [20.1](01-what-pretraining-actually-trains-on.md). Along the way, turning those knobs to predict text well forced the model to encode:
  - grammar and sentence structure
  - a huge amount of world knowledge (facts that appeared in the training text)
  - common patterns of reasoning, formatting, and style
- None of that general-purpose knowledge is specific to any one downstream task — it's useful raw material for almost *any* task involving language.
- **Transfer learning** is the act of taking those already-useful knobs and reusing them as the starting point for something new, rather than reinitializing them at random and re-learning all of that from scratch.

## What actually gets "transferred"

- It's literally the numbers — the weight values themselves — copied over from the pretrained model into the new model.
- The new model isn't a different architecture bolted onto the old one; in the simplest case it's the *exact same* network, just given a different starting point for its knobs before further training begins.
- This is why choosing a good pretrained starting point matters — you're not just picking an architecture, you're picking an entire set of already-learned knowledge to inherit.

## From words to math

| Plain English | Symbol | Meaning |
|---|---|---|
| starting point without pretraining | `θ₀ = random` | knobs know nothing; every unit of the task must be learned |
| starting point with pretraining | `θ₀ = θ_pretrained` | knobs already encode grammar, facts, patterns |
| the new, specific task's data | `(x, y)` pairs | typically far smaller than the pretraining corpus |
| what training now has to learn | `θ_pretrained → θ*` | a much shorter journey than `random → θ*` |

```
random start:        θ₀ = random           →  needs huge data + huge compute to reach θ*
transfer-learning start:  θ₀ = θ_pretrained →  needs far less data + compute to reach θ*
```

Both paths use the exact same training loop from [5.1 — What Training Actually Does](../05-how-machines-learn/01-what-training-actually-does.md) — gradient descent shrinking a loss. Transfer learning doesn't change *how* training works; it changes *where the knobs start*, and that starting point is most of the advantage.

**Check yourself:** Two teams train a model to classify customer support tickets. Team A initializes their model with random weights. Team B initializes theirs with the weights from a model pretrained on next-word prediction over billions of words. Which team likely needs far less labeled ticket data to reach the same accuracy, and why?

**Next:** [20.3 — Finetuning vs. Pretraining from Scratch](03-finetuning-vs-pretraining-from-scratch.md)
