# 34.1 — Every Piece You've Learned, on One Page

**One-sentence idea:** everything in this course is one of five phases — math, classic models, neural networks, transformers/LLMs, or production engineering — and each phase exists only to make the next one possible.

**Builds on:** [33.3 — Model Parallelism](../33-distributed-training/03-model-parallelism.md)

## The picture

```
 PHASE 1            PHASE 2            PHASE 3             PHASE 4              PHASE 5
 Math               Classic ML         Neural Nets         Transformers/LLMs    Production
 Modules 1-5        Modules 6-11       Modules 12-18        Modules 19-27        Modules 28-33
┌───────────┐     ┌────────────┐     ┌─────────────┐     ┌───────────────┐     ┌───────────────┐
│ vectors   │     │ regression │     │ neurons     │     │ self-attention│     │ frameworks    │
│ dot prod  │ ──▶ │ trees      │ ──▶ │ backprop    │ ──▶ │ pretraining   │ ──▶ │ data pipelines│
│ gradients │     │ boosting   │     │ optimizers  │     │ embeddings    │     │ serving       │
│ loss      │     │ evaluation │     │ CNNs/RNNs   │     │ RAG, agents   │     │ monitoring    │
│ training  │     │ features   │     │ attention   │     │ finetune/LoRA │     │ distributed tr│
└───────────┘     └────────────┘     └─────────────┘     └───────────────┘     └───────────────┘
      │                  │                  │                    │                    │
      ▼                  ▼                  ▼                    ▼                    ▼
 "what a model      "learning is       "attention is        "an LLM is a         "a model is a
  and a weight        just gradient     just weighted         giant next-token    piece of software
  even are"           descent, over     lookup, done          predictor with      that has to run,
                       and over"         at every layer"       tools bolted on"    stay correct, and
                                                                                    get monitored"
```

Each phase is the *prerequisite vocabulary* for the phase after it — you cannot skip one and understand the next. That's why the course is ordered this way, and why this lesson can only be written now.

## The everyday version

- **Phase 1 — Math foundations ([Module 1](../01-ml-mindset/01-programming-vs-ml.md)–[Module 5](../05-how-machines-learn/01-what-training-actually-does.md)).** Gave you the raw vocabulary — what a model is, what a vector and a dot product are, what a derivative and a gradient are, what probability and loss mean — so that "training" could later be defined precisely as one sentence: repeatedly nudge weights opposite their gradient of the loss ([5.1](../05-how-machines-learn/01-what-training-actually-does.md)).
- **Phase 2 — Classic ML models ([Module 6](../06-linear-and-logistic-regression/01-what-a-weight-is.md)–[Module 11](../11-feature-engineering/01-what-a-feature-is.md)).** Took that training loop and built the first real, working models on top of it — lines ([6.2](../06-linear-and-logistic-regression/02-linear-regression.md)), probabilities ([6.3](../06-linear-and-logistic-regression/03-logistic-regression.md)), question-trees ([7.1](../07-trees-and-forests/01-a-decision-tree-is-20-questions.md)), and forests/boosted ensembles of them ([7.4](../07-trees-and-forests/04-a-random-forest-is-many-trees-voting.md), [8.1](../08-gradient-boosting/01-learning-from-the-last-models-mistakes.md)) — and taught you to actually trust a model's number via honest evaluation ([10.1](../10-model-evaluation/01-why-you-never-test-on-training-data.md)) and good inputs ([11.1](../11-feature-engineering/01-what-a-feature-is.md)). This mattered for what came next because a neural network is, underneath, still "weights times inputs plus a nonlinearity" — just with far more of them.
- **Phase 3 — Neural networks ([Module 12](../12-neural-networks-from-scratch/01-what-a-single-neuron-computes.md)–[Module 18](../18-attention-mechanism/01-why-attention-was-invented.md)).** Stacked the single weighted sum from [6.1](../06-linear-and-logistic-regression/01-what-a-weight-is.md) into layers of neurons ([12.2](../12-neural-networks-from-scratch/02-stacking-neurons-into-layers.md)), worked out how to assign blame to every one of those weights via backpropagation ([13.3](../13-backpropagation/03-backprop-as-passing-blame-backward.md)), gave the gradient-descent loop from [5.1](../05-how-machines-learn/01-what-training-actually-does.md) a faster engine (Adam, [14.4](../14-optimization/04-adam.md)), kept huge networks from just memorizing (dropout, [15.3](../15-regularization/03-dropout.md)), and built the two specialist architectures — convolution for grids ([16.2](../16-cnns/02-convolution.md)) and recurrence for sequences ([17.2](../17-rnns-and-lstms/02-the-rnn-hidden-state.md)) — whose limits (the vanishing gradient of [17.3](../17-rnns-and-lstms/03-the-vanishing-gradient-problem.md)) are the exact reason attention ([18.1](../18-attention-mechanism/01-why-attention-was-invented.md)) had to be invented.
- **Phase 4 — Transformers and LLMs ([Module 19](../19-transformers/01-self-attention-on-a-whole-sentence.md)–[Module 27](../27-ai-agents/03-the-agent-loop.md)).** Took attention and made it the *entire* architecture ([19.1](../19-transformers/01-self-attention-on-a-whole-sentence.md)), pretrained it at massive scale on raw text ([20.1](../20-pretraining-and-finetuning/01-what-pretraining-actually-trains-on.md)), gave every word a learned coordinate in meaning-space ([21.1](../21-embeddings/01-turning-words-into-vectors.md)) that made semantic search possible ([23.1](../23-vector-databases/01-why-searching-by-meaning-needs-vectors.md)), and turned a raw next-token predictor into something steerable and useful through prompting ([24.1](../24-prompt-engineering/01-what-a-prompt-actually-controls.md)), retrieval-augmentation ([25.1](../25-rag/01-why-llms-need-outside-knowledge.md)), lightweight finetuning ([26.3](../26-finetuning-llms/03-lora.md)), and finally tool-using agents ([27.2](../27-ai-agents/02-tools-and-function-calling.md)). This mattered because none of it is magic on top of Phase 3 — it's the same weights, gradients, and attention math, arranged at a scale and with a training objective ("predict the next token") that happens to generalize astonishingly well.
- **Phase 5 — Production engineering ([Module 28](../28-ai-application-frameworks/01-why-these-frameworks-exist.md)–[Module 33](../33-distributed-training/01-why-one-machine-stops-being-enough.md)).** Everything so far assumed a model that already exists and behaves. This phase is what it takes to get a model *built and kept correct* at real scale: reliable data pipelines feeding training ([29.1](../29-data-pipelines/01-what-a-data-pipeline-actually-does.md)), experiment tracking so "which run produced this model" is always answerable ([30.1](../30-experiment-tracking/01-why-it-worked-on-my-laptop-isnt-enough.md)), serving infrastructure so predictions actually reach users with acceptable latency ([31.1](../31-model-serving/01-getting-a-trained-model-into-production.md)), monitoring so you find out when the world has moved past your training data ([32.1](../32-ml-monitoring/01-why-models-get-worse-over-time.md)), and distributed training so "the model is too big for one machine" stops being a blocker ([33.2](../33-distributed-training/02-data-parallelism.md), [33.3](../33-distributed-training/03-model-parallelism.md)).

## From words to math — the whole course's formula index

```
 ŷ = f(x; θ)                         a model is a function with trainable knobs   (1.2)
 ŷ = w · x + b                       a weight vector, dotted with features        (6.1, 2.3)
 σ(z) = 1 / (1 + e^-z)               squashes any number into a 0-1 probability   (6.3)
 L(θ) = (1/n) Σᵢ loss(yᵢ, f(xᵢ;θ))    average wrongness across all examples        (4.4, 5.1)
 θ ← θ - η ∇L(θ)                     gradient descent: the entire training loop   (3.4, 5.1)
 ∂L/∂w via chain rule, layer by layer  backpropagation: blame, assigned backward   (13.2, 13.3)
 vₜ ← βvₜ₋₁ + (1-β)∇L(θ)             momentum: remember which way you were going  (14.3)
 Adam = momentum + per-weight step size, adapted from gradient history            (14.4)
 L_reg = L + λΣw²  (or Σ|w|)          penalize large weights (L2 / L1)            (15.2)
 Attention(Q,K,V) = softmax(QKᵀ/√d)V  weighted lookup: "what should I focus on"   (18.2, 19.1)
 next-token prediction: P(token | everything before it)   the LLM pretraining objective (20.1)
 embedding(word) ∈ ℝᵏ                a learned coordinate for meaning             (21.1)
 cosine_similarity(a, b)              how "nearby" two embeddings are             (21.2, 23.2)
 retrieved_chunks = nearest_k(query_embedding, vector_index)   the "R" in RAG      (23.2, 25.2)
 prompt = system + retrieved context + user turn + history      what the LLM sees (24.1, 25.4)
 SE(p̂) = √(p(1-p)/n)                is a metric drift real, or just noise         (10.4, 32.2)
```

Notice the shape: almost every line is still `θ ← θ - η∇L(θ)` wearing a different costume. That repetition, not any single formula, is the real takeaway of this course.

**Check yourself:** Pick any two adjacent phases above and explain, in one sentence each, what the earlier phase had to give you before the later phase could exist.

**Next:** [34.2 — An End-to-End System, Traced Through](02-an-end-to-end-system-traced-through.md)
