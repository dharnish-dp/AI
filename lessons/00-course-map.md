# Course Map — Sequence of Record

This file is the single source of truth for lesson order. Every module is a folder; every
lesson inside it is one file teaching exactly one idea, with a diagram, an everyday analogy,
and a "From words to math" section tying the concept to its real notation. Lessons only assume
the lesson immediately before them — no forward references.

**Status: the entire course (all 34 modules, 117 lessons) is written in this format.**

## Module 1 — ML Mindset · `01-ml-mindset/`
1. [Programming vs. ML](01-ml-mindset/01-programming-vs-ml.md) — rules-first code vs. learning rules from data
2. [What Is a Model](01-ml-mindset/02-what-is-a-model.md) — a function with adjustable knobs
3. [Types of Learning](01-ml-mindset/03-types-of-learning.md) — supervised, unsupervised, reinforcement
4. [Training vs. Inference](01-ml-mindset/04-training-vs-inference.md) — the two modes every model has

## Module 2 — Vectors and Matrices · `02-vectors-and-matrices/`
1. [What Is a Vector](02-vectors-and-matrices/01-what-is-a-vector.md)
2. [What Is a Matrix](02-vectors-and-matrices/02-what-is-a-matrix.md)
3. [The Dot Product](02-vectors-and-matrices/03-the-dot-product.md)
4. [Matrix Multiplication](02-vectors-and-matrices/04-matrix-multiplication.md)
5. [Why ML Uses Matrices](02-vectors-and-matrices/05-why-ml-uses-matrices.md)

## Module 3 — Rate of Change and Gradients · `03-rate-of-change-and-gradients/`
1. [What a Derivative Means](03-rate-of-change-and-gradients/01-what-a-derivative-means.md)
2. [Slope Tells You Which Way to Go](03-rate-of-change-and-gradients/02-slope-tells-you-which-way-to-go.md)
3. [The Gradient](03-rate-of-change-and-gradients/03-the-gradient.md)
4. [Gradient Descent](03-rate-of-change-and-gradients/04-gradient-descent.md)

## Module 4 — Probability and Statistics · `04-probability-and-statistics/`
1. [What Probability Measures](04-probability-and-statistics/01-what-probability-measures.md)
2. [Mean and Variance](04-probability-and-statistics/02-mean-and-variance.md)
3. [Distributions](04-probability-and-statistics/03-distributions.md)
4. [What a Loss Function Measures](04-probability-and-statistics/04-what-a-loss-function-measures.md)

## Module 5 — How Machines Learn · `05-how-machines-learn/`
1. [What Training Actually Does](05-how-machines-learn/01-what-training-actually-does.md)
2. [Gradient Descent, Step by Step](05-how-machines-learn/02-gradient-descent-step-by-step.md)
3. [Overfitting vs. Underfitting](05-how-machines-learn/03-overfitting-vs-underfitting.md)

## Module 6 — Linear & Logistic Regression · `06-linear-and-logistic-regression/`
1. [What a Weight Is](06-linear-and-logistic-regression/01-what-a-weight-is.md)
2. [Linear Regression](06-linear-and-logistic-regression/02-linear-regression.md)
3. [Logistic Regression](06-linear-and-logistic-regression/03-logistic-regression.md)
4. [Reading a Trained Model's Coefficients](06-linear-and-logistic-regression/04-reading-a-trained-models-coefficients.md)

## Module 7 — Trees and Forests · `07-trees-and-forests/`
1. [A Decision Tree Is 20 Questions](07-trees-and-forests/01-a-decision-tree-is-20-questions.md)
2. [How a Tree Picks Its Questions](07-trees-and-forests/02-how-a-tree-picks-its-questions.md)
3. [Why a Single Tree Overfits](07-trees-and-forests/03-why-a-single-tree-overfits.md)
4. [A Random Forest Is Many Trees Voting](07-trees-and-forests/04-a-random-forest-is-many-trees-voting.md)

## Module 8 — Gradient Boosting · `08-gradient-boosting/`
1. [Learning From the Last Model's Mistakes](08-gradient-boosting/01-learning-from-the-last-models-mistakes.md)
2. [Weak Learners, Added One at a Time](08-gradient-boosting/02-weak-learners-added-one-at-a-time.md)
3. [Boosting vs. a Random Forest](08-gradient-boosting/03-boosting-vs-a-random-forest.md)

## Module 9 — Unsupervised Learning · `09-unsupervised-learning/`
1. [Finding Structure With No Labels](09-unsupervised-learning/01-finding-structure-with-no-labels.md)
2. [Clustering](09-unsupervised-learning/02-clustering.md)
3. [Dimensionality Reduction](09-unsupervised-learning/03-dimensionality-reduction.md)

## Module 10 — Model Evaluation · `10-model-evaluation/`
1. [Why You Never Test on Training Data](10-model-evaluation/01-why-you-never-test-on-training-data.md)
2. [Accuracy Isn't Enough](10-model-evaluation/02-accuracy-isnt-enough.md)
3. [The Confusion Matrix](10-model-evaluation/03-the-confusion-matrix.md)
4. [Cross-Validation](10-model-evaluation/04-cross-validation.md)

## Module 11 — Feature Engineering · `11-feature-engineering/`
1. [What a Feature Is](11-feature-engineering/01-what-a-feature-is.md)
2. [Scaling](11-feature-engineering/02-scaling.md)
3. [Encoding Categories](11-feature-engineering/03-encoding-categories.md)
4. [Creating New Features From Existing Ones](11-feature-engineering/04-creating-new-features.md)

## Module 12 — Neural Networks From Scratch · `12-neural-networks-from-scratch/`
1. [What a Single Neuron Computes](12-neural-networks-from-scratch/01-what-a-single-neuron-computes.md)
2. [Stacking Neurons Into Layers](12-neural-networks-from-scratch/02-stacking-neurons-into-layers.md)
3. [Why You Need an Activation Function](12-neural-networks-from-scratch/03-why-you-need-an-activation-function.md)
4. [The Forward Pass, Step by Step](12-neural-networks-from-scratch/04-the-forward-pass-step-by-step.md)

## Module 13 — Backpropagation · `13-backpropagation/`
1. [Whose Fault Was the Error?](13-backpropagation/01-whose-fault-was-the-error.md)
2. [The Chain Rule, Without the Notation](13-backpropagation/02-the-chain-rule-without-the-notation.md)
3. [Backprop: Passing Blame Backward](13-backpropagation/03-backprop-as-passing-blame-backward.md)

## Module 14 — Optimization · `14-optimization/`
1. [Gradient Descent at Neural-Network Scale](14-optimization/01-gradient-descent-at-neural-network-scale.md)
2. [Learning Rate](14-optimization/02-learning-rate.md)
3. [Momentum](14-optimization/03-momentum.md)
4. [Adam](14-optimization/04-adam.md)

## Module 15 — Regularization · `15-regularization/`
1. [Why Bigger Models Overfit More](15-regularization/01-why-bigger-models-overfit-more.md)
2. [L1 and L2 Penalties](15-regularization/02-l1-l2-penalties.md)
3. [Dropout](15-regularization/03-dropout.md)
4. [Early Stopping](15-regularization/04-early-stopping.md)

## Module 16 — CNNs · `16-cnns/`
1. [Why Images Need a Different Kind of Network](16-cnns/01-why-images-need-a-different-kind-of-network.md)
2. [Convolution](16-cnns/02-convolution.md)
3. [Pooling](16-cnns/03-pooling.md)
4. [A Typical CNN, Layer by Layer](16-cnns/04-a-typical-cnn-layer-by-layer.md)

## Module 17 — RNNs and LSTMs · `17-rnns-and-lstms/`
1. [Why Sequences Need Memory](17-rnns-and-lstms/01-why-sequences-need-memory.md)
2. [The RNN Hidden State](17-rnns-and-lstms/02-the-rnn-hidden-state.md)
3. [The Vanishing Gradient Problem](17-rnns-and-lstms/03-the-vanishing-gradient-problem.md)
4. [LSTM Gates](17-rnns-and-lstms/04-lstm-gates.md)

## Module 18 — Attention Mechanism · `18-attention-mechanism/`
1. [Why Attention Was Invented](18-attention-mechanism/01-why-attention-was-invented.md)
2. [Query, Key, Value](18-attention-mechanism/02-query-key-value.md)
3. [Attention Weights](18-attention-mechanism/03-attention-weights.md)

## Module 19 — Transformers · `19-transformers/`
1. [Self-Attention on a Whole Sentence](19-transformers/01-self-attention-on-a-whole-sentence.md)
2. [Inside One Transformer Block](19-transformers/02-inside-one-transformer-block.md)
3. [Why Transformers Scale Better Than RNNs](19-transformers/03-why-transformers-scale-better-than-rnns.md)

## Module 20 — Pretraining and Finetuning · `20-pretraining-and-finetuning/`
1. [What Pretraining Actually Trains On](20-pretraining-and-finetuning/01-what-pretraining-actually-trains-on.md)
2. [Transfer Learning](20-pretraining-and-finetuning/02-transfer-learning.md)
3. [Finetuning vs. Pretraining From Scratch](20-pretraining-and-finetuning/03-finetuning-vs-pretraining-from-scratch.md)

## Module 21 — Embeddings · `21-embeddings/`
1. [Turning Words Into Vectors](21-embeddings/01-turning-words-into-vectors.md)
2. [Similar Meaning Equals Nearby Vectors](21-embeddings/02-similar-meaning-equals-nearby-vectors.md)
3. [How Embeddings Get Learned](21-embeddings/03-how-embeddings-get-learned.md)

## Module 22 — LLM APIs · `22-llm-apis/`
1. [What Actually Happens When You Call an LLM API](22-llm-apis/01-what-actually-happens-when-you-call-an-llm-api.md)
2. [Tokens](22-llm-apis/02-tokens.md)
3. [Prompts vs. Completions](22-llm-apis/03-prompts-vs-completions.md)

## Module 23 — Vector Databases · `23-vector-databases/`
1. [Why Searching by Meaning Needs Vectors](23-vector-databases/01-why-searching-by-meaning-needs-vectors.md)
2. [Nearest-Neighbor Search, Intuitively](23-vector-databases/02-nearest-neighbor-search.md)
3. [When You Actually Need a Vector Database](23-vector-databases/03-when-you-actually-need-a-vector-database.md)

## Module 24 — Prompt Engineering · `24-prompt-engineering/`
1. [What a Prompt Actually Controls](24-prompt-engineering/01-what-a-prompt-actually-controls.md)
2. [Few-Shot Examples](24-prompt-engineering/02-few-shot-examples.md)
3. [System Prompts vs. User Prompts](24-prompt-engineering/03-system-prompts-vs-user-prompts.md)

## Module 25 — RAG · `25-rag/`
1. [Why LLMs Need Outside Knowledge](25-rag/01-why-llms-need-outside-knowledge.md)
2. [Retrieve, Then Generate](25-rag/02-retrieve-then-generate.md)
3. [Chunking and Embedding Documents](25-rag/03-chunking-and-embedding-documents.md)
4. [Putting the Full RAG Pipeline Together](25-rag/04-putting-the-full-rag-pipeline-together.md)

## Module 26 — Finetuning LLMs · `26-finetuning-llms/`
1. [When Finetuning Beats Better Prompting](26-finetuning-llms/01-when-finetuning-beats-better-prompting.md)
2. [What Actually Changes During Finetuning](26-finetuning-llms/02-what-actually-changes-during-finetuning.md)
3. [LoRA: Finetuning Without Touching Every Weight](26-finetuning-llms/03-lora.md)

## Module 27 — AI Agents · `27-ai-agents/`
1. [What Makes Something an "Agent" and Not Just a Chatbot](27-ai-agents/01-what-makes-something-an-agent.md)
2. [Tools and Function Calling](27-ai-agents/02-tools-and-function-calling.md)
3. [The Agent Loop — Plan, Act, Observe, Repeat](27-ai-agents/03-the-agent-loop.md)

## Module 28 — AI Application Frameworks · `28-ai-application-frameworks/`
1. [Why These Frameworks Exist](28-ai-application-frameworks/01-why-these-frameworks-exist.md)
2. [Chains vs. Agents](28-ai-application-frameworks/02-chains-vs-agents.md)
3. [How to Pick One (or None)](28-ai-application-frameworks/03-how-to-pick-one-or-none.md)

## Module 29 — Data Pipelines · `29-data-pipelines/`
1. [What a Data Pipeline Actually Does](29-data-pipelines/01-what-a-data-pipeline-actually-does.md)
2. [Extract, Transform, Load](29-data-pipelines/02-extract-transform-load.md)
3. [Batch vs. Streaming](29-data-pipelines/03-batch-vs-streaming.md)

## Module 30 — Experiment Tracking · `30-experiment-tracking/`
1. [Why "It Worked on My Laptop" Isn't Enough](30-experiment-tracking/01-why-it-worked-on-my-laptop-isnt-enough.md)
2. [What to Log for Every Run](30-experiment-tracking/02-what-to-log-for-every-run.md)
3. [Comparing Runs Fairly](30-experiment-tracking/03-comparing-runs-fairly.md)

## Module 31 — Model Serving · `31-model-serving/`
1. [Getting a Trained Model into Production](31-model-serving/01-getting-a-trained-model-into-production.md)
2. [Batch vs. Real-Time Inference](31-model-serving/02-batch-vs-real-time-inference.md)
3. [Serving Infrastructure Basics](31-model-serving/03-serving-infrastructure-basics.md)

## Module 32 — ML Monitoring · `32-ml-monitoring/`
1. [Why Models Get Worse Over Time](32-ml-monitoring/01-why-models-get-worse-over-time.md)
2. [Data Drift, Intuitively](32-ml-monitoring/02-data-drift.md)
3. [What to Actually Monitor in Production](32-ml-monitoring/03-what-to-actually-monitor-in-production.md)

## Module 33 — Distributed Training · `33-distributed-training/`
1. [Why One Machine Stops Being Enough](33-distributed-training/01-why-one-machine-stops-being-enough.md)
2. [Data Parallelism](33-distributed-training/02-data-parallelism.md)
3. [Model Parallelism](33-distributed-training/03-model-parallelism.md)

## Module 34 — The Complete ML System · `34-the-complete-ml-system/`
1. [Every Piece You've Learned, on One Page](34-the-complete-ml-system/01-every-piece-youve-learned-on-one-page.md)
2. [An End-to-End System, Traced Through](34-the-complete-ml-system/02-an-end-to-end-system-traced-through.md)
3. [Where to Go From Here](34-the-complete-ml-system/03-where-to-go-from-here.md)

---

**Format, every lesson:** one-sentence idea → builds-on link → an ASCII diagram (`## The
picture`) → an everyday analogy in bullets (`## The everyday version`) → the real equation or
mechanism tied explicitly back to the analogy (`## From words to math`) → a check-yourself
question → a link to the next lesson. No lesson assumes anything from a later lesson. Start at
[Module 1, Lesson 1](01-ml-mindset/01-programming-vs-ml.md) and follow the "Next" links straight
through to [the end](34-the-complete-ml-system/03-where-to-go-from-here.md).
