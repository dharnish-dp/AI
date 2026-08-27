# 26.2 — What Actually Changes During Finetuning

**One-sentence idea:** finetuning is the exact same training loop you already know, just starting from pretrained weights instead of random ones, and run briefly on a small, task-specific dataset.

**Builds on:** [26.1 — When Finetuning Beats Better Prompting](01-when-finetuning-beats-better-prompting.md)

## The picture

```
   TRAINING FROM SCRATCH                    FINETUNING
   (Module 5)                               (this lesson)

   θ₀ = random                              θ₀ = θ_pretrained   ← already knows
        │                                        │                 grammar, facts,
        ▼                                        ▼                 general patterns
   ┌─────────────────────┐                 ┌─────────────────────┐
   │ θ ← θ - η∇L(θ)      │  repeat          │ θ ← θ - η∇L(θ)      │  repeat, but
   │ (same update rule)  │  MANY times      │ (same update rule)  │  only a FEW steps
   └─────────────────────┘                 └─────────────────────┘
        │                                        │
        ▼                                        ▼
   huge dataset needed                     small, labeled,
   (billions of tokens)                    task-specific dataset
                                            (hundreds-thousands of examples)
```

## The everyday version

- Recall the gradient-descent loop from [5.1 — What Training Actually Does](../05-how-machines-learn/01-what-training-actually-does.md): show examples, measure how wrong the guesses are, nudge every weight a little to be less wrong, repeat.
- Finetuning does *nothing new* mechanically — it's that identical loop.
- The only two things that change:
  - **Where the knobs start.** Instead of random weights, you start from a model that's already been pretrained — the transfer-learning idea from [20.2 — Transfer Learning](../20-pretraining-and-finetuning/02-transfer-learning.md). Most of what the model needs (grammar, facts, general reasoning) is already baked in.
  - **What data you show it.** Instead of a giant, general-purpose corpus, you show it a smaller, curated set of examples of the exact task you want: `(instruction, ideal response)` pairs, or `(input, correctly formatted output)` pairs.
- Because the starting point is already so capable, finetuning usually needs far less data and far fewer training steps than pretraining did — sometimes just a few passes over a few thousand examples, not billions of tokens.

## Why this is risky in a way pretraining wasn't

- A small dataset is exactly the situation where [5.3 — Overfitting vs. Underfitting](../05-how-machines-learn/03-overfitting-vs-underfitting.md) warned you to be careful.
- Pretraining sees so much varied text that memorizing any one example is nearly impossible.
- A finetuning set of a few hundred or thousand examples is small enough that the model *can* start memorizing specific examples word-for-word instead of learning the general pattern behind them — the same overfitting signature: training loss keeps dropping while performance on new, unseen inputs gets worse.
- This is why finetuning runs are usually short (a handful of epochs, not indefinite training) and why held-out validation examples matter just as much here as they did in Module 5.

## From words to math

| Plain English | Symbol | Same as before? |
|---|---|---|
| the update rule | `θ ← θ - η∇L(θ)` | identical to [5.1](../05-how-machines-learn/01-what-training-actually-does.md) |
| starting point | `θ₀ = θ_pretrained` (not random) | the transfer-learning change from [20.2](../20-pretraining-and-finetuning/02-transfer-learning.md) |
| training data | small, labeled, task-specific `(x, y)` pairs | far smaller than pretraining's corpus |
| number of steps | typically few epochs, stopped early | shorter, to avoid overfitting |

```
finetuning  =  the SAME loop  +  a pretrained starting point  +  a smaller, narrower dataset
```

Nothing about the math of `θ ← θ - η∇L(θ)` is different. What's different is *where you start* and *what you show it* — and both of those change the practical risk profile, not the algorithm itself.

**Check yourself:** Two teams finetune the same pretrained model on the same 500-example dataset. Team A trains for 3 epochs; Team B trains for 30 epochs. Training loss for Team B is far lower — but which team is more likely to have a model that performs worse on brand-new inputs, and why?

**Next:** [26.3 — LoRA: Finetuning Without Touching Every Weight](03-lora.md)
