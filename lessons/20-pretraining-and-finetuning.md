# Lesson 20 — Pre-training & Fine-tuning: Transfer Learning at Scale

## Goal
Understand why pre-training on massive text corpora produces general-purpose
models and how fine-tuning adapts them to specific tasks efficiently.

## Prerequisites
Lesson 19 — Transformers

## After This Lesson You Will Be Able To
- Explain what a language model learns during pre-training
- Derive the cross-entropy gradient and connect it to perplexity by hand
- Fine-tune a BERT or GPT model on custom datasets
- Apply LoRA for parameter-efficient fine-tuning and compute its parameter savings
- Apply instruction tuning (the technique behind ChatGPT)
- Understand RLHF at a conceptual level

---

## What Pre-training Actually Learns

Pre-training on billions of tokens of text forces the model to compress and represent
the patterns in language into its weights.

```
To predict "The cat sat on the ___" → "mat"
The model must learn:
  - Grammar (what words can follow "the")
  - Semantics (cats and mats co-occur in this idiom)
  - Common sense (cats commonly sit on surfaces)
  - Context ("cat" and "sat" constrain the next word)
```

After pre-training, model weights encode:
- Word meanings and relationships
- Grammatical rules
- World knowledge (facts seen in training data)
- Common patterns and phrases

**This knowledge transfers to downstream tasks** — even without any task-specific training.

### Perplexity — Turning Cross-Entropy Into a Number You Can Feel

Pre-training loss IS the cross-entropy loss from Lesson 04 — averaged over every
next-token prediction across billions of tokens. But "cross-entropy = 0.71" doesn't
build intuition on its own. **Perplexity fixes that: `perplexity = exp(average cross-entropy loss)`.**

```
Model predicts the TRUE next token with these probabilities across 3 tokens:
  token 1: model gave the correct next word probability 0.8   → cross-entropy = -ln(0.8) = 0.223
  token 2: model gave the correct next word probability 0.3   → cross-entropy = -ln(0.3) = 1.204
  token 3: model gave the correct next word probability 0.5   → cross-entropy = -ln(0.5) = 0.693

  average cross-entropy = (0.223 + 1.204 + 0.693) / 3 = 0.707
  perplexity = exp(0.707) ≈ 2.03
```

**Why this number is intuitive:** a perplexity of 2.03 means the model is, on
average, about as "confused" as if it had to choose uniformly at random among
~2 equally likely next tokens at every step. A perfect model (always predicts
the true token with probability 1.0) has cross-entropy 0 → perplexity `exp(0)=1`
— no confusion at all. A model no better than guessing uniformly among a 50,000-word
vocabulary has perplexity ≈ 50,000. **This is why "GPT-2 has perplexity ~20 on
this benchmark" is meaningful** — it's a stand-in for "effective number of
plausible next words the model is choosing between," and it's the standard metric
for comparing language models on held-out text.

```python
import numpy as np
probs = [0.8, 0.3, 0.5]                       # true-next-token probability the model assigned
cross_entropies = [-np.log(p) for p in probs]
avg_ce = np.mean(cross_entropies)
perplexity = np.exp(avg_ce)
print(f"avg cross-entropy: {avg_ce:.3f}, perplexity: {perplexity:.2f}")   # 0.707, 2.03 — matches by hand
```

### Deriving the Gradient of Cross-Entropy w.r.t. Logits

Every next-token prediction step feeds raw logits `z = (z_1, ..., z_V)` (one per
vocabulary entry) through softmax to get probabilities `p_i = exp(z_i) / Σ_j exp(z_j)`.
If the true next token is index `t`, the one-hot label is `y` (y_t = 1, all other
y_i = 0), and the per-token loss is `L = -Σ_i y_i ln(p_i) = -ln(p_t)`.

Rewrite the loss directly in terms of the logits so we can differentiate cleanly:

```
L = -ln(p_t)
  = -ln( exp(z_t) / Σ_j exp(z_j) )
  = -z_t + ln( Σ_j exp(z_j) )                      (log of a quotient = difference of logs)
```

Now take `∂L/∂z_k` for an arbitrary logit index `k`, term by term:

```
∂/∂z_k [ -z_t ]              = -𝟙[k = t]            (only nonzero when k is the true index)

∂/∂z_k [ ln Σ_j exp(z_j) ]   = (1 / Σ_j exp(z_j)) · ∂/∂z_k [Σ_j exp(z_j)]
                              = (1 / Σ_j exp(z_j)) · exp(z_k)          (all other terms in the sum vanish)
                              = p_k                                    (this is exactly the softmax definition)

∂L/∂z_k = p_k - 𝟙[k = t] = p_k - y_k
```

**The gradient of cross-entropy w.r.t. the logits is just `p - y`** — the softmax
output vector minus the one-hot label, elementwise. No chain rule through an
intermediate nonlinearity is needed because the log in cross-entropy exactly
cancels the exp in softmax. This is why softmax+cross-entropy is used as a pair
almost everywhere in classification and language modeling: the combined gradient
is numerically simple and well-behaved (bounded in `[-1, 1]` per element).

### A Harder Worked Example — 5-Token Vocabulary, Two Positions, With Gradients

The example above was given probabilities directly. Here we start from raw
**logits** (what a real model outputs), compute softmax, loss, gradient, and the
sequence-level perplexity — end to end, by hand.

Vocabulary: `{A=0, B=1, C=2, D=3, E=4}`. Two time-steps in a training sequence.

```
POSITION 1 — true next token = B (index 1)
  logits z1 = [1.2, 3.0, 0.5, -0.2, 0.1]
  exp(z1)   = [3.320, 20.086, 1.649, 0.819, 1.105]
  Σ exp(z1) = 26.978
  p1        = [0.1231, 0.7445, 0.0611, 0.0304, 0.0410]   (each divided by 26.978)

  loss1 = -ln(p1_B) = -ln(0.7445) = 0.2950
  grad1 = p1 - y1  (y1 = one-hot at index 1)
        = [0.1231, 0.7445 - 1, 0.0611, 0.0304, 0.0410]
        = [ 0.1231, -0.2555,  0.0611,  0.0304,  0.0410]

POSITION 2 — true next token = D (index 3)
  logits z2 = [0.3, -1.0, 2.0, 2.5, 0.0]
  exp(z2)   = [1.350, 0.368, 7.389, 12.183, 1.000]
  Σ exp(z2) = 22.290

  p2        = [0.0606, 0.0165, 0.3315, 0.5465, 0.0449]

  loss2 = -ln(p2_D) = -ln(0.5465) = 0.6042
  grad2 = p2 - y2  (y2 = one-hot at index 3)
        = [0.0606, 0.0165, 0.3315, 0.5465 - 1, 0.0449]
        = [0.0606, 0.0165, 0.3315, -0.4535, 0.0449]

SEQUENCE-LEVEL METRICS (average over the 2 positions, exactly how pre-training loss is reported):
  average cross-entropy = (0.2950 + 0.6042) / 2 = 0.4496
  perplexity            = exp(0.4496) ≈ 1.568
```

Notice the pattern in both gradients: the entry at the *true* index is always
negative (pushing that logit up during gradient descent, since the update is
`z ← z - lr · grad`), and every other entry is positive and proportional to how
much probability mass the model wrongly assigned there — position 1's largest
"wrong" entry is A at `0.1231` (the model wasn't sure between A and B), while
position 2's is C at `0.3315` (the model confused D and C). This is exactly the
information gradient descent uses to sharpen the model's next-token predictions
one step at a time, across billions of steps during pre-training.

```python
import numpy as np

def softmax(z):
    e = np.exp(z - np.max(z))     # subtract max for numerical stability, doesn't change result
    return e / e.sum()

z1, z2 = np.array([1.2, 3.0, 0.5, -0.2, 0.1]), np.array([0.3, -1.0, 2.0, 2.5, 0.0])
p1, p2 = softmax(z1), softmax(z2)
loss1, loss2 = -np.log(p1[1]), -np.log(p2[3])          # true idx = 1, then 3
grad1, grad2 = p1 - np.eye(5)[1], p2 - np.eye(5)[3]     # p - one_hot

avg_ce = (loss1 + loss2) / 2
print(f"loss1={loss1:.4f} loss2={loss2:.4f} avg_ce={avg_ce:.4f} perplexity={np.exp(avg_ce):.3f}")
# loss1=0.2950 loss2=0.6042 avg_ce=0.4496 perplexity=1.568 — matches the hand computation
```

---

## The Scaling Laws

Chinchilla scaling law (DeepMind 2022):

```
Optimal number of training tokens ≈ 20× model parameters

GPT-3 (175B params) → optimally trained on ~3.5T tokens
LLaMA-2 (7B params) → optimally trained on 2T tokens

Larger model with same compute ≠ better than smaller model with more data.
Token/parameter ratio matters as much as raw model size.
```

Practical implication: a well-trained 7B model often beats a poorly-trained 70B model.

---

## Fine-tuning — Adapting to Your Task

Fine-tuning updates pre-trained weights for a specific task using much less data.

```
PRE-TRAINED MODEL KNOWS:  language, facts, patterns
YOUR TASK NEEDS:          classify sentiment / answer questions / extract entities

Fine-tuning: show the model your labeled examples
→ weights adjust slightly to specialize
→ preserve general language knowledge
→ add task-specific knowledge
```

### Full Fine-tuning

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import load_dataset
import numpy as np
from sklearn.metrics import accuracy_score

# Task: classify customer support tickets into categories
model_name = "bert-base-uncased"
tokenizer  = AutoTokenizer.from_pretrained(model_name)
model      = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=5)

# Load your dataset (format: {'text': [...], 'label': [...]})
dataset = load_dataset("csv", data_files={"train": "train.csv", "test": "test.csv"})

def tokenize(examples):
    return tokenizer(examples['text'], padding="max_length",
                     truncation=True, max_length=256)

tokenized_dataset = dataset.map(tokenize, batched=True)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, predictions)}

training_args = TrainingArguments(
    output_dir="./ticket-classifier",
    learning_rate=2e-5,           # much lower than typical — we don't want to destroy pretrained features
    per_device_train_batch_size=16,
    num_train_epochs=3,
    warmup_ratio=0.1,             # warmup for first 10% of steps
    weight_decay=0.01,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset['train'],
    eval_dataset=tokenized_dataset['test'],
    compute_metrics=compute_metrics,
)

trainer.train()
```

**Key rules for fine-tuning learning rate:**
- Pre-trained models: `lr = 1e-5 to 5e-5` (much smaller than pre-training)
- Too high → destroys learned features (catastrophic forgetting)
- Too low → doesn't learn your task

### Deriving the Warmup + Cosine Decay Schedule (`warmup_ratio=0.1` from the code above)

`TrainingArguments(warmup_ratio=0.1)` isn't magic — it defines a two-piece function
of the training step `s`. Let `T` = total training steps, `W = warmup_ratio · T` =
number of warmup steps, `lr_max` = the peak learning rate, `lr_min` = the floor
(usually 0).

```
PHASE 1 — LINEAR WARMUP (0 ≤ s ≤ W):
  lr(s) = lr_max · (s / W)
  → grows linearly from 0 at step 0 to lr_max at step W

PHASE 2 — COSINE DECAY (W < s ≤ T):
  progress(s) = (s - W) / (T - W)                      ∈ [0, 1]
  lr(s) = lr_min + 0.5 · (lr_max - lr_min) · (1 + cos(π · progress(s)))
  → smoothly decays from lr_max (at progress=0, cos(0)=1) to lr_min (at progress=1, cos(π)=-1)
```

**Why warmup at all?** At step 0, the optimizer's Adam moment estimates
(`m`, `v` from Lesson 04's gradient descent variants) are all zero and the first
few gradients are noisy and can be very large — taking a full-sized step
immediately can push weights into a bad region before the optimizer has any
sense of the loss landscape. Ramping the lr up linearly lets the first few
hundred steps be small, cautious corrections while `m` and `v` stabilize.

**Worked example** — `T = 1000` total steps, `warmup_ratio = 0.1` → `W = 100`,
`lr_max = 2e-5`, `lr_min = 0`:

```
s = 50   (inside warmup):
  lr(50) = 2e-5 · (50/100) = 1e-5

s = 100  (peak, end of warmup):
  lr(100) = 2e-5 · (100/100) = 2e-5

s = 550  (halfway through decay):
  progress = (550 - 100) / (1000 - 100) = 450/900 = 0.5
  lr(550) = 0 + 0.5·(2e-5 - 0)·(1 + cos(π·0.5)) = 0.5·2e-5·(1 + 0) = 1e-5

s = 1000 (final step):
  progress = (1000-100)/(1000-100) = 1.0
  lr(1000) = 0.5·2e-5·(1 + cos(π)) = 0.5·2e-5·(1 - 1) = 0
```

The learning rate rises `0 → 2e-5` over the first 100 steps, then eases back
down to `0` by step 1000, spending the most time near the peak rate where most
of the useful learning happens, and touching zero only at the very last step.

---

## Parameter-Efficient Fine-tuning — LoRA

Full fine-tuning updates **every** weight matrix in the model — for a 7B-parameter
model that means storing 7B trainable parameters, 7B gradients, and (with Adam)
2×7B optimizer moment buffers, in addition to the model weights themselves. That's
roughly 4 copies of the model in memory just for training bookkeeping. LoRA
("Low-Rank Adaptation") avoids this by **freezing the pre-trained weight matrix
entirely** and learning a small correction to it instead.

```
Standard forward pass through a weight matrix W0 ∈ R^(d×k):
  h = W0 x

LoRA forward pass — freeze W0, add a learned LOW-RANK update ΔW = B·A:
  h = W0 x + (α/r) · B A x

  A ∈ R^(r×k)   — maps input down to a small rank-r space   (initialized random)
  B ∈ R^(d×r)   — maps that r-dim space back up to output d  (initialized to ZERO)
  r  ≪ min(d, k)                                            — the "rank" (e.g. r=8)
  α  — a scaling constant (LoRA "alpha"), usually set so α/r ≈ 1-2
```

Because `B` starts at all zeros, `ΔW = BA = 0` at initialization — the fine-tuned
model is numerically identical to the base model on step 0, and LoRA only starts
changing behavior as `A` and `B` pick up gradient signal. **Only `A` and `B` are
trainable; `W0` never receives a gradient update.**

### Deriving the LoRA Gradients

Let `u = A x` (an r-dimensional vector, the "bottleneck" activation), so
`h = W0 x + (α/r) B u`. Suppose the loss gradient flowing back into `h` is
`δ = ∂L/∂h` (shape `d×1`, computed by backprop from everything downstream). Apply
the chain rule to each trainable matrix:

```
∂L/∂B = ∂L/∂h · ∂h/∂B = (α/r) · δ · uᵀ                     (outer product, shape d×r — matches B)

∂L/∂u = ∂h/∂u · δ  ... via chain rule: ∂L/∂u = (α/r) · Bᵀ δ  (shape r×1)

∂L/∂A = ∂L/∂u · ∂u/∂A = (α/r) · Bᵀ δ · xᵀ                   (outer product, shape r×k — matches A)
```

`W0` is excluded from this computation entirely — `torch.no_grad()` or
`requires_grad_(False)` on `W0` means the autograd graph never computes
`∂L/∂W0`, so no gradient, no optimizer state, and no memory is spent on it.

### Worked Example — Exact Parameter Counts for a Real-Sized Model

Take a transformer with `d_model = 4096` (LLaMA-2-7B's hidden size), 32 layers,
and LoRA applied to the query and value projection matrices (`W_Q`, `W_V`, each
`4096 × 4096`) in every layer, with rank `r = 8`.

```
ONE 4096×4096 MATRIX, FULL FINE-TUNING:
  trainable params = 4096 × 4096 = 16,777,216   (≈16.78M per matrix)

ONE 4096×4096 MATRIX, LoRA WITH r=8:
  A: r × k = 8 × 4096 = 32,768
  B: d × r = 4096 × 8 = 32,768
  trainable params = 32,768 + 32,768 = 65,536

  REDUCTION for this single matrix = 16,777,216 / 65,536 = 256×

ACROSS THE WHOLE MODEL — Q and V in all 32 layers (2 matrices × 32 layers = 64 matrices):
  full fine-tuning trainable params = 16,777,216 × 64 = 1,073,741,824   (≈1.074B)
  LoRA trainable params             = 65,536 × 64     = 4,194,304       (≈4.19M)

  LoRA is 1,073,741,824 / 4,194,304 = 256× smaller for these matrices
  As a fraction of the FULL 7B model: 4,194,304 / 7,000,000,000 ≈ 0.0599%
```

**LoRA trains roughly 0.06% of the total parameters of a 7B model** (just on Q/V;
extending to all attention and MLP projections raises this to ~0.1-0.5%, still
two to three orders of magnitude below full fine-tuning) while keeping the
optimizer state proportional to that same tiny parameter count — this is why
LoRA fine-tuning of a 7B model fits on a single 24GB consumer GPU where full
fine-tuning would need well over 100GB.

```python
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf")

lora_config = LoraConfig(
    r=8,                                   # rank — matches the worked example above
    lora_alpha=16,                        # α, so α/r = 16/8 = 2 (the scaling factor in the derivation)
    target_modules=["q_proj", "v_proj"],  # only these matrices get an A/B pair
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# trainable params: 4,194,304 || all params: 6,738,415,616 || trainable%: 0.0622
# matches the hand-computed 0.0599% within rounding (peft's count includes minor extra terms)
```

---

## Instruction Tuning — From Language Model to Assistant

A base language model just predicts the next token. It doesn't know how to follow
instructions or have a conversation.

**Instruction tuning:** fine-tune on examples of (instruction → good response) pairs.

```
Training examples:
  Input:  "Summarize this article: [article text]"
  Output: "The article discusses..."

  Input:  "Translate to French: Hello, how are you?"
  Output: "Bonjour, comment allez-vous?"

  Input:  "What is the capital of France?"
  Output: "The capital of France is Paris."
```

The model learns: when given an instruction, generate a helpful response.
This is how ChatGPT, Claude, and all chat models are built on top of base LLMs.

### The FLAN Format

```python
# Instruction fine-tuning data format (one of many formats):
training_example = {
    "instruction": "Classify the sentiment of the following review as positive or negative.",
    "input": "This product broke after two days of use.",
    "output": "Negative"
}

# Build the prompt:
def format_instruction(example):
    if example['input']:
        prompt = f"### Instruction:\n{example['instruction']}\n\n### Input:\n{example['input']}\n\n### Response:\n"
    else:
        prompt = f"### Instruction:\n{example['instruction']}\n\n### Response:\n"
    return {"text": prompt + example['output']}
```

---

## RLHF — Reinforcement Learning from Human Feedback

Base LLMs trained purely on next-token prediction can:
- Generate harmful content
- Be verbose and unhelpful
- Say false things confidently
- Refuse nothing

RLHF trains a model that's helpful, harmless, and honest.

```
STEP 1 — SUPERVISED FINE-TUNING (SFT):
  Fine-tune base LLM on high-quality human-written responses
  → Model learns the format and style of good responses

STEP 2 — REWARD MODEL TRAINING:
  For each prompt, sample two model responses.
  Human annotator picks which is better.
  Train a reward model: RM(prompt, response) → score
  → RM learns to predict human preference

STEP 3 — PPO (Proximal Policy Optimization):
  Use RL to optimize the LLM to maximize RM score:
    response = LLM(prompt)
    reward = RM(prompt, response)
    Update LLM to increase reward

  KL-divergence constraint: don't drift too far from SFT model
  (prevents "reward hacking" — gaming the reward model with nonsensical outputs)
```

**Modern alternative: DPO (Direct Preference Optimization)**
Skips the RL step. Directly optimizes the LLM on preference pairs.
Much simpler to implement, similar or better results than RLHF.

---

## What LLMs Can and Cannot Do

```
CAN DO (after instruction tuning):
  ✅ Follow instructions of arbitrary complexity
  ✅ Write code in any language
  ✅ Summarize, translate, reformat text
  ✅ Answer questions about training data knowledge
  ✅ Reason step-by-step through problems
  ✅ Few-shot learning from examples in the prompt

CANNOT DO (limitations):
  ❌ Know about events after training cutoff
  ❌ Look things up / access the internet (without tools)
  ❌ Do reliable arithmetic for large numbers
  ❌ Guarantee factual accuracy (hallucination)
  ❌ Execute code (without a code execution tool)
  ❌ Maintain state across conversations (without memory system)
```

---

## Choosing the Right Pre-trained Model

| Model | Size | Best For |
|---|---|---|
| BERT-base | 110M | Text classification, NER, fast inference |
| RoBERTa-base | 125M | Better BERT, understanding tasks |
| DeBERTa-v3-large | 900M | Best classification accuracy |
| GPT-2 | 1.5B | Text generation, language modeling |
| Mistral-7B | 7B | Instruction following, good reasoning |
| LLaMA-3-8B | 8B | Best small open model |
| Llama-3-70B | 70B | Near GPT-4 quality, open weights |
| GPT-4 | Unknown | Best overall, via API only |
| Claude 3.5 Sonnet | Unknown | Top-tier reasoning, via API |

---

## Failure Modes & Production War Stories

### 1. Catastrophic forgetting from a 10x-too-high learning rate

A team fine-tuned `bert-base-uncased` on a 5-class support-ticket classifier
using `lr=5e-4` instead of the recommended `5e-5` — a typo that was 10x too
high. Task training accuracy hit 98% by the end of epoch 1, which looked like
success. But a held-out general-language probe (MNLI-style entailment
accuracy, which the base model scored 84% on before fine-tuning) had collapsed
to 61% — the model had overwritten grammatical and semantic knowledge to
over-fit the narrow 5-way signal. **Diagnosis:** the team only tracked
task-specific validation loss, so the regression on general capability was
invisible until a QA engineer ran the model against an unrelated internal
benchmark. **Fix:** dropped `lr` to `2e-5`, added a 10% linear warmup
(see the warmup derivation above), and re-ran. Task accuracy reached 95% and
MNLI probe accuracy held at 82% — nearly matching the pre-fine-tuning baseline.

### 2. Overfitting on a 300-example fine-tuning set

Full fine-tuning (all 110M BERT-base parameters) on a 300-example labeled
dataset for 10 epochs produced this loss curve: train loss `1.8 → 0.05` by
epoch 8, while validation loss bottomed out at `0.90` at epoch 2 and then rose
to `1.6` by epoch 10 — a textbook overfitting curve, diverging right after
epoch 2. With only 300 examples and 110M trainable parameters, the model had
roughly 370,000 parameters per training example — vastly more capacity than
the data could constrain. **Diagnosis:** per-epoch train/val loss logging made
the divergence point (epoch 2-3) obvious on a simple plot. **Fix:** switched to
LoRA with `r=8` (from the worked example above, ~0.4-0.6% of parameters
trainable) plus early stopping at epoch 2. Validation loss held at `0.85`
instead of climbing, and test-set accuracy rose from 71% (overfit full
fine-tune) to 89% (LoRA + early stopping) — fewer trainable parameters acted
as a built-in regularizer.

### 3. Loss spike and NaN from skipping warmup entirely

A pre-training run on a freshly initialized 1.3B-parameter model used
`lr=3e-4` from step 0 with no warmup. Loss looked fine initially (`4.1` at
step 0) but exploded to `11.3` by step 200 and hit `NaN` by step 340. Gradient
norm — normally `1-5` for this architecture — spiked to `850` around step 300.
**Diagnosis:** plotting gradient norm per step (not just loss) showed
exponential growth starting around step 150, well before the loss itself
visibly diverged — gradient norm is a leading indicator, loss is a lagging
one. **Fix:** added a 2,000-step linear warmup ramping `lr` from `0` to `3e-4`,
plus gradient-norm clipping at `1.0`. Loss decreased smoothly from `4.1` to
`2.3` over the first 2,000 steps with no spikes over the next 50,000 steps.

### 4. Tokenizer mismatch between the pre-trained checkpoint and the fine-tuning script

A team fine-tuned a model that was pre-trained with a 32,000-token BPE
vocabulary, but their fine-tuning script accidentally loaded a differently
configured tokenizer checkpoint (50,000 tokens) from a similarly-named
repository. Training loss looked completely normal, dropping to `0.3` within
an epoch — but generated text was gibberish. **Diagnosis:** loss alone gave no
warning because the model was successfully learning to predict *something*
consistent — just under the wrong token-ID-to-string mapping (embedding row
4321 meant one sub-word in the pre-training vocabulary and a different one in
the fine-tuning vocabulary, so the model was quietly re-learning noise). The
mismatch was caught by decoding a batch of token IDs back to text mid-training
and reading the result. **Fix:** verified the tokenizer's vocab size (32,000
vs 32,000) and vocab file hash matched the base model exactly before
re-running fine-tuning. Generation became coherent immediately, and task
accuracy went from 12% (essentially random for a 5-way task) to 91%.

### 5. Gradient underflow in QLoRA (4-bit quantized base + fp16 adapters)

Fine-tuning a 7B model loaded in 4-bit NF4 quantization with LoRA adapters
computed in `fp16`, using `lr=2e-4`. By step 500, roughly 40% of adapter
gradient values were landing at exactly `0.0` — fp16's smallest representable
normal magnitude is about `6.1e-5`, and the added quantization noise from the
4-bit base weights pushed many true gradient values below that threshold,
where they silently rounded to zero. **Diagnosis:** a histogram of gradient
magnitudes per step showed the fraction of exact zeros growing from 2% at
step 50 to 40% at step 500 — a signature of dtype underflow, not a healthy
sparsifying signal. **Fix:** switched the LoRA adapter compute dtype to `bf16`
(same exponent range as fp32, ~`1e-38` minimum normal, far below where the
real gradients lived) and kept fp32 optimizer master weights. The zero-gradient
fraction dropped back under 1%, and loss resumed its decline from a `1.9`
plateau down to `1.1` over the next 1,000 steps.

---

## Summary

- Pre-training forces models to compress all language patterns into weights
- Cross-entropy's gradient w.r.t. logits is simply `p - y` (softmax output minus one-hot label)
- Perplexity = `exp(average cross-entropy loss)` — an intuitive "effective number of choices" metric
- Fine-tuning adapts pre-trained models to specific tasks with much less data
- Use lr=1e-5 to 5e-5 for fine-tuning (preserve pre-trained features), with linear warmup + cosine decay
- LoRA freezes the base weights and trains a low-rank update `ΔW = (α/r)·B·A`, often 100-300x fewer trainable parameters
- Instruction tuning: fine-tune on (instruction, response) pairs → chat model
- RLHF: optimize for human preference using reinforcement learning
- DPO: simpler alternative to RLHF, directly optimizes on preference pairs

---

## Check Your Understanding — Q&A

### Q1. Why is the learning rate for fine-tuning much lower than for pre-training?

**Answer:** Pre-trained weights encode valuable general knowledge. High learning rates
during fine-tuning would make large gradient updates that overwrite this knowledge
("catastrophic forgetting"). With a low lr (1e-5 to 5e-5), updates are small —
the model learns the new task without losing its understanding of language. Think of
it as gentle nudging toward the task, not re-learning from scratch.

---

### Q2. A base GPT model can't follow instructions. How does instruction tuning fix this?

**Answer:** A base model is trained purely to predict the next token in web text. It learns
patterns of language but not the pattern "if given an instruction, generate a useful response."
Instruction tuning fine-tunes on thousands of (instruction, good response) pairs. The model
learns to recognize the instruction format and associate it with generating helpful responses
in that format. The pre-trained language knowledge is retained; only the behavioral pattern
of responding to instructions is added.

---

### Q3. What is catastrophic forgetting and when does it happen in fine-tuning?

**Answer:** Catastrophic forgetting is when fine-tuning on a new task causes the model to
lose performance on previously learned tasks. It happens when: (1) learning rate is too high
(large weight updates erase old patterns), (2) fine-tuning dataset is too large relative to
pre-training (model dominantly optimizes for new task), or (3) fine-tuning for too many epochs.
Solutions: low learning rate, LoRA (fine-tune only small adapter matrices, freeze most weights),
multi-task fine-tuning (include diverse tasks simultaneously).

---

### Q4. Why does RLHF include a KL-divergence constraint against the SFT model?

**Answer:** Without a constraint, PPO would optimize aggressively for reward model score.
The reward model is imperfect — it can be "gamed" by degenerate outputs (repetitive text,
gibberish) that happen to score highly. The KL-divergence penalty measures how far the
current model's output distribution has drifted from the SFT model. By penalizing large
drift, it keeps the model producing coherent language while optimizing for helpfulness.
This balance between reward and KL-penalty is critical — too much reward → reward hacking,
too much KL penalty → model barely improves from SFT.

---

## Interview-Level Drills

### D1. Derive the gradient of cross-entropy loss w.r.t. the logits for a softmax classifier. Why is this pairing used almost universally?

**Answer:** With logits `z`, softmax `p_i = exp(z_i)/Σ_j exp(z_j)`, and one-hot
label `y` (true index `t`), the loss is `L = -ln(p_t) = -z_t + ln(Σ_j exp(z_j))`.
Differentiating: `∂L/∂z_k = -𝟙[k=t] + exp(z_k)/Σ_j exp(z_j) = p_k - y_k`. So the
gradient is exactly `p - y`, elementwise, bounded in `[-1, 1]`. This pairing is
used everywhere because the `ln` in cross-entropy exactly cancels the `exp` in
softmax — no messy chain-rule term from differentiating softmax on its own
(which would otherwise require the full Jacobian `∂p_i/∂z_k = p_i(𝟙[i=k]-p_k)`).
The result is numerically stable and directly interpretable: the gradient at
each vocabulary slot is "how much more/less probability mass I should have put
there," which is exactly the signal you want driving gradient descent.

### D2. Why does full fine-tuning on a small dataset overfit faster than LoRA, in terms of parameter count and effective capacity?

**Answer:** Overfitting risk scales with the ratio of trainable parameters to
training examples. Full fine-tuning of BERT-base updates all 110M parameters;
with 300 training examples that's ~370,000 parameters per example — more than
enough capacity to memorize the training set outright, which is exactly the
`train loss 1.8→0.05, val loss 0.90→1.6` divergence pattern seen in production.
LoRA with rank `r=8` on the attention projections trains roughly 0.4-0.6% of
those parameters (from the worked example: 4.19M out of ~110M-7B depending on
model size). Restricting the update to a rank-8 correction acts as an implicit
regularizer — the model can only express changes in an 8-dimensional subspace
per matrix, which is nowhere near enough capacity to memorize 300 arbitrary
examples, forcing it to find genuinely generalizable patterns instead. This is
precisely why the production case above saw val loss hold at 0.85 (LoRA) vs.
diverge to 1.6 (full fine-tuning) on the same data.

### D3. What breaks, mechanically, when you fine-tune with a learning rate 10-100x too high?

**Answer:** Gradient descent's update is `θ ← θ - lr · ∇L(θ)`. If `lr` is 10x
too high, each step moves 10x farther along the gradient direction than the
local linear approximation of the loss surface justifies — the update
overshoots the nearby minimum and can land in a region where the loss is
*higher* than before the step, or where gradients are even larger, compounding
the problem (this is the mechanism behind the loss-spike war story above,
where gradient norm grew from ~2 to 850 within 150 steps). For fine-tuning
specifically, even before divergence, an lr that's merely 10x too high (e.g.
`5e-4` instead of `5e-5`) makes each update large enough to overwrite the
fine-grained pre-trained feature directions — this is catastrophic forgetting,
observed directly as task accuracy going up while a held-out general-capability
probe collapses (84% → 61% MNLI accuracy in the war story above).

### D4. Your fine-tuning loss doesn't decrease at all after 500 steps. What's the first thing you check, and in what order?

**Answer:** Work from the most likely — and cheapest to check — cause upward:
(1) **Learning rate is effectively zero** — check the actual `lr` value logged
per step, not just the config; a warmup misconfiguration or an accidentally
frozen optimizer can leave it at 0. (2) **Gradients aren't flowing** — print
`param.grad` norms for a few layers; if they're all `None` or exactly `0`,
check that `requires_grad=True` on the intended parameters and that the loss
actually depends on them (a broken forward pass can silently detach a branch).
(3) **Labels are misaligned or wrong** — decode a batch of `(input, label)`
pairs back to text and read them; off-by-one indexing or a shuffled label
column produces a model trying to fit noise, which often shows as flat loss
near `ln(num_classes)` (random-guessing loss) rather than decreasing. (4)
**Loss function / logits shape mismatch** — verify logits shape is
`(batch, num_classes)` and matches what the loss function expects; a silent
broadcasting bug can compute the "wrong" loss that happens to look plausible.
(5) Only after ruling out 1-4: consider the model/task genuinely being hard,
and check if a higher lr, more capacity (rank, if using LoRA), or more data
is needed.

### D5. Derive why perplexity equals `exp(cross-entropy loss)`, and explain what perplexity of 1 vs. perplexity equal to the vocabulary size means.

**Answer:** Cross-entropy loss for one token is `L = -ln(p_true)`, so
`p_true = exp(-L)`. Averaged over `N` tokens, `avg_L = (1/N)Σ_i -ln(p_i) =
-ln( (Π_i p_i)^(1/N) )` — the average negative log-likelihood is the negative
log of the *geometric mean* of the per-token probabilities. Exponentiating both
sides: `exp(avg_L) = 1 / (Π_i p_i)^(1/N)` — perplexity is the reciprocal of the
geometric-mean probability the model assigned to the tokens it actually saw.
A perfect model always assigns probability 1.0 to the true token, so
`avg_L = -ln(1) = 0` and `perplexity = exp(0) = 1` — the model is never
"choosing" between more than one option, it's certain every time. A model no
better than uniform random guessing over a vocabulary of size `V` assigns
probability `1/V` to everything, giving `avg_L = -ln(1/V) = ln(V)` and
`perplexity = exp(ln V) = V` — the model is, on average, as confused as if it
had to pick uniformly among all `V` tokens. Any real trained model sits
somewhere between 1 and `V`; a perplexity of 20 on a 50,000-word vocabulary
means the model behaves, on average, as if choosing among just 20 plausible
next words rather than the full 50,000.

### D6. LoRA's update `ΔW = BA` is rank-`r`, far below the full rank of `W0`. What's mathematically lost by restricting the update to be low-rank, and when does that loss matter?

**Answer:** A matrix `ΔW ∈ R^(d×k)` has full rank up to `min(d,k)` — for a
`4096×4096` matrix that's rank up to 4096, meaning it could in principle encode
4096 independent directions of change. `BA` with `B ∈ R^(d×r)`, `A ∈ R^(r×k)`
has rank at most `r` (e.g. `r=8`) — the update is constrained to live in an
8-dimensional subspace of the full 4096-dimensional space of possible changes.
Empirically (Hu et al., 2021 — the LoRA paper) this loss of expressivity
matters little for adapting a model to a new *style*, *format*, or *narrow
domain*, because the intrinsic dimensionality of the needed change is small —
most of the "knowledge" needed already exists in the pre-trained weights, and
only a small correction is needed to surface it correctly for the new task.
It matters more when the target task requires genuinely new capabilities that
have no representation anywhere in the pre-trained weights (e.g. teaching an
entirely new language the base model never saw), where a low-rank correction
may not have enough degrees of freedom and either a higher rank `r`, more
target modules, or full fine-tuning becomes necessary. In practice, `r=8-64`
covers the large majority of production fine-tuning use cases.

---

## Hands-On Practice Tasks

### Task — Apply This Lesson's Key Skill Right Now

The code in this lesson teaches you the concept. Now do the hard part:

**Run every code example in this lesson** on your machine. Don't just read — type and run.

**The Single Most Important Exercise for This Lesson:**

Pick the most complex code example in this lesson. Do the following in order:
1. Run it as-is and confirm you get the expected output
2. Modify ONE thing (a hyperparameter, a model size, a data transformation)
3. Re-run and observe what changed. Write down in a notebook: what changed, why
4. Try to break it — introduce a shape bug, wrong loss, missing step. Read the error.
5. Fix it without looking at the original — use the error message to guide you

**Why this works:** The top 1% encounter more errors than anyone else — and they fix them faster.
Every error you debug is a permanent memory: "this error means that." There is no shortcut.

## What Top 1% Engineers Know

**The gap between knowing and doing is enormous.**

Reading this lesson and running the examples puts you in the top 20% — most engineers
only read documentation and copy-paste. Running the examples with modifications puts you
in the top 10%. Writing the key algorithm from memory puts you in the top 5%.
Building a complete project from scratch puts you in the top 1%.

**The formula is simple:**
- Read the concept once to understand
- Run the code to see it work
- Modify the code to deepen understanding
- Rebuild from scratch to cement it
- Apply to a new problem to master it
