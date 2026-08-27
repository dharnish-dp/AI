# 19.3 — Why Transformers Scale Better Than RNNs

**One-sentence idea:** because every word's attention over every other word is one big matrix multiplication rather than a step-by-step loop, a transformer can process an entire sentence at once on parallel hardware, while an RNN is stuck waiting for step 1 to finish before it can even start step 2.

**Builds on:** [19.2 — Inside One Transformer Block](02-inside-one-transformer-block.md)

## The picture

```
   RNN — strictly sequential, one word must wait for the previous one
   step:    1  →  2  →  3  →  4  →  5  →  6  →  ...  →  n
   time:  ▓▓▓▓▓  ▓▓▓▓▓  ▓▓▓▓▓  ▓▓▓▓▓  ▓▓▓▓▓  ▓▓▓▓▓        ▓▓▓▓▓
          (each step's hidden state needs the previous step's result)
          total time  ∝  n   (grows with sentence length, no shortcuts)

   TRANSFORMER — every word's self-attention computed together
   step:    1
   time:  ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓
          (one matrix multiply, all n words handled in the same pass)
          total time  ∝  1   per layer, if you have enough parallel hardware
```

## The everyday version

- Picture two ways of grading 30 exam papers:
  - **RNN way:** one grader reads paper 1, finishes it, then reads paper 2 building on notes from paper 1, then paper 3 building on paper 2, and so on. Paper 30 can't be touched until papers 1–29 are all done, in order.
  - **Transformer way:** the same 30 papers are photocopied and handed to 30 graders standing in a room at the same time, each free to glance at any other grader's notes as needed. All 30 finish in roughly the time it takes to grade *one* paper, not thirty.
- This is the practical reason transformers took over from RNNs — not because self-attention is a smarter *idea* than a hidden state, but because it maps onto how GPUs actually work.
- A GPU's whole design is "do the same operation on thousands of numbers simultaneously." [2.5 — Why ML Uses Matrices](../02-vectors-and-matrices/05-why-ml-uses-matrices.md) already made this point for a single matrix multiply: `Xw` computes predictions for a thousand houses in one operation instead of a thousand separate loop iterations.
- Self-attention (lesson 19.1) is built entirely out of matrix multiplications (`QKᵀ`, then multiplying by `V`) — so an entire sentence's attention, across every word, is exactly the kind of operation a GPU chews through in one pass.
- An RNN's hidden state (from [17.2 — The RNN Hidden State](../17-rnns-and-lstms/02-the-rnn-hidden-state.md)) is defined recursively — step `t`'s output is a required input to step `t+1`. There is no way to skip ahead: you cannot compute the hidden state at word 50 without having already computed it at words 1 through 49, no matter how much parallel hardware you throw at it.

## Why this matters in practice

- Training time scales very differently: an RNN's per-layer cost grows with sequence length in a way that *cannot* be parallelized away, while a transformer's per-layer attention cost, though it also grows with sequence length, is computed in parallel across the whole sequence in a single pass.
- This is the single biggest reason modern large language models are transformers, not RNNs: the same GPU hardware improvements that made large-scale training feasible at all pay off directly for transformers, and only partially for RNNs.
- The tradeoff isn't free — the `n × n` attention grid from lesson 19.1 means transformers use more memory as sentences get longer — but "more memory, done in parallel" has been a far easier problem for hardware to solve than "strictly sequential, no matter how much hardware you have."

## From words to math

| Plain English | Symbol |
|---|---|
| RNN: steps needed before word `n`'s hidden state is known | `n` sequential steps — unavoidable |
| transformer: steps needed before word `n`'s attention output is known | `1` parallel step (the whole `QKᵀ` matrix multiply) |
| RNN per-layer cost profile | sequential in `n`, parallel hardware can't shorten the critical path |
| transformer per-layer cost profile | parallel in `n`, one matrix multiply per layer (the `Xw`-style operation from [2.5](../02-vectors-and-matrices/05-why-ml-uses-matrices.md)) |

```
   RNN critical path:            step1 → step2 → step3 → ... → stepn
                                  (n unavoidable sequential hops)

   Transformer critical path:    QKᵀ  (one matrix multiply, all n words)
                                  (1 hop, regardless of n, given enough hardware)
```

**Check yourself:** If you double the length of the input sentence, why does an RNN's *minimum* processing time roughly double no matter how many GPUs you add, while a transformer's processing time per layer can stay closer to constant if you add enough parallel hardware?

**Next:** Module 19 complete. Continue to Module 20 — Pretraining and Finetuning (see [00-course-map.md](../00-course-map.md); not yet rewritten in this format).
