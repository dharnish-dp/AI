# Lesson 26 — Fine-tuning LLMs: LoRA & PEFT

## Goal
Learn to fine-tune large language models efficiently using LoRA — the technique
that makes LLM fine-tuning accessible without multi-GPU clusters.

## Prerequisites
Lesson 20 — Pre-training & Fine-tuning, Lesson 25 — RAG

## After This Lesson You Will Be Able To
- Explain why full fine-tuning LLMs is impractical for most teams
- Implement LoRA fine-tuning with the PEFT library
- Know when to fine-tune vs use RAG vs prompt engineering
- Fine-tune a 7B LLM on a single GPU

---

## When to Fine-tune vs RAG vs Prompting

```
PROMPT ENGINEERING:
  When: The base model already knows how to do the task
        You need results fast (no training time)
  Limitation: Context window limits how much you can provide
              Can't change the model's core behavior

RAG:
  When: Task requires access to specific documents/knowledge
        Knowledge changes frequently (new documents added regularly)
        You need citations/sources in responses
  Limitation: Retrieval can fail; context window limits

FINE-TUNING:
  When: You need the model to learn a specific style, format, or behavior
        You have hundreds/thousands of (input, output) examples
        Inference must be fast (fine-tuned models need less prompting)
        RAG quality is insufficient for the task
  Cost: Training time, compute, data collection
```

---

## Why Full Fine-tuning Is Impractical

```
LLaMA-3-8B parameters: 8 billion
Memory for training:
  - Parameters (FP32): 8B × 4 bytes = 32 GB
  - Gradients:         8B × 4 bytes = 32 GB
  - Optimizer states (Adam): 8B × 8 bytes = 64 GB
  Total: ~128 GB GPU RAM → requires 2-4 A100 GPUs

A100 GPU cost: ~$3/hour on cloud
Training 1000 steps: ~$30-100+

Most teams can't do this for experimentation.
```

---

## LoRA — Low-Rank Adaptation

LoRA's insight: **we don't need to update all 8 billion weights**.
We only need to add a small update matrix to each attention layer.

```
FULL FINE-TUNING:
  W_new = W_pretrained + ΔW       (ΔW has same size as W — billions of params)

LoRA:
  W_new = W_pretrained + B × A    (B and A are much smaller low-rank matrices)

  If W is (d_out × d_in) = (4096 × 4096) = 16M parameters
  With rank r=16:
    A has shape (r × d_in)  = (16 × 4096) = 65K parameters
    B has shape (d_out × r) = (4096 × 16) = 65K parameters
  
  LoRA update: 65K + 65K = 130K parameters (vs 16M = 122× reduction!)

Total trainable parameters in 8B model with LoRA:
  Full: 8,000,000,000 parameters
  LoRA (r=16): ~10,000,000 parameters (0.1% of total!)
```

### Why Does Low-Rank Work?

```
Weight updates during fine-tuning have low intrinsic rank.
The important changes in fine-tuning lie in a low-dimensional subspace.
A rank-16 approximation captures most of the task-specific adaptation.

Mathematically: if the gradient matrix ΔW has most variance in a few directions,
a low-rank matrix can approximate it effectively.
This is empirically verified — LoRA matches full fine-tuning on many tasks.
```

### Full Derivation: The Parameter Count Reduction Formula

Start from a dense weight matrix W with shape `(d_out × d_in)`. Full fine-tuning
must store and update every entry:

```
N_full = d_out × d_in
```

LoRA replaces the update ΔW with a product of two skinny matrices:
`ΔW = B × A`, where `B` has shape `(d_out × r)` and `A` has shape `(r × d_in)`,
with `r << min(d_in, d_out)`. Matrix multiplication rules require the inner
dimension `r` to match, and the product `B×A` reconstructs a `(d_out × d_in)`
matrix — same shape as ΔW, but built from far fewer free parameters:

```
N_lora = (d_out × r) + (r × d_in) = r × (d_out + d_in)
```

The reduction factor is the ratio:

```
Reduction = N_full / N_lora = (d_out × d_in) / [r × (d_out + d_in)]
```

For the common case of a square matrix (`d_in = d_out = d`, true for every
attention projection in a transformer), this simplifies cleanly:

```
Reduction = d² / [r × 2d] = d / (2r)
```

**This is the key insight in one line: reduction scales linearly with d and
inversely with r.** Double the rank → half the reduction factor. Double the
hidden size → double the reduction factor. This is *why* LoRA gets more
efficient (relatively) on bigger models, and why picking too small an `r` on
a model with large `d` can still leave you with millions of trainable params.

### Worked Example 1 — Single Matrix, Rank 8 (a harder case than the r=16 example above)

Take the same `4096×4096` projection matrix but drop to rank `r=8`:

```
N_full = 4096 × 4096 = 16,777,216 parameters

N_lora = r × (d_out + d_in) = 8 × (4096 + 4096) = 8 × 8192 = 65,536 parameters

Reduction = N_full / N_lora = 16,777,216 / 65,536 = 256.0×
Percent of original size = 65,536 / 16,777,216 = 0.3906%

Sanity check via the simplified square formula: d/(2r) = 4096/(2×8) = 4096/16 = 256.0×  ✓ matches exactly
```

Halving the rank from 16 to 8 doubled the reduction factor (128× → 256×),
exactly as the `d/(2r)` relationship predicts.

### Worked Example 2 — A Full Transformer Block (LLaMA-2-7B architecture, rank 16, all 7 linear layers)

LLaMA-2-7B has `d_model = 4096`, MLP intermediate size `d_ff = 11008`, and 32
transformer blocks. Each block has 4 attention projections
(`q_proj, k_proj, v_proj, o_proj`, each `4096×4096`) and 3 MLP projections
(`gate_proj`, `up_proj`: `4096×11008`; `down_proj`: `11008×4096`). Apply LoRA
with `r=16` to **all seven** matrices in the block.

**Step 1 — LoRA params per attention matrix (square, d=4096):**
```
N_lora = 16 × (4096 + 4096) = 16 × 8192 = 131,072 params
4 attention matrices → 4 × 131,072 = 524,288 params
```

**Step 2 — LoRA params per MLP matrix (rectangular, d_in≠d_out):**
```
gate_proj / up_proj: N_lora = 16 × (4096 + 11008) = 16 × 15,104 = 241,664 params  (each)
down_proj:            N_lora = 16 × (11008 + 4096) = 16 × 15,104 = 241,664 params (same, sum is symmetric)
3 MLP matrices → 3 × 241,664 = 724,992 params
```

**Step 3 — Total LoRA params for one block:**
```
524,288 + 724,992 = 1,249,280 ≈ 1.25M trainable params per block
```

**Step 4 — Compare to full fine-tuning of the same block:**
```
Attention dense: 4 × (4096 × 4096) = 4 × 16,777,216 = 67,108,864 params
MLP dense:       3 × (4096 × 11008) = 3 × 45,088,768 = 135,266,304 params
Total dense per block = 67,108,864 + 135,266,304 = 202,375,168 ≈ 202.4M params

Block-level reduction = 202,375,168 / 1,249,280 ≈ 162.0×
```

**Step 5 — Scale to the whole 7B model (32 blocks):**
```
Total dense transformer-block params  = 32 × 202,375,168 = 6,476,005,376 ≈ 6.48B
  (the remaining ~0.5B comes from embeddings, output head, and norms — consistent with "7B")

Total LoRA trainable params  = 32 × 1,249,280 = 39,976,960 ≈ 40M params
Trainable % of full model  = 40M / 7B ≈ 0.57%
```

This matches what `model.print_trainable_parameters()` reports in practice
when LoRA is applied to every linear layer of a 7B model at r=16 — typically
40-80M trainable parameters, i.e. well under 1% of the full model.

---

## Implementing LoRA with HuggingFace PEFT

```python
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM
from datasets import Dataset
import torch

# 1. Load base model
model_name = "meta-llama/Llama-3.2-1B"   # small enough for CPU/single GPU demo
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token   # LLaMA doesn't have a pad token

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,    # half precision: halves memory usage
    device_map="auto"             # automatically distribute across available GPUs
)

# 2. Configure LoRA
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,                    # rank — higher = more capacity but more memory
    lora_alpha=32,           # scaling factor = alpha/r controls the magnitude of LoRA updates
    target_modules=[         # which layers to apply LoRA to
        "q_proj", "v_proj",  # query and value projections in attention (minimum)
        # "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"  # more layers
    ],
    lora_dropout=0.1,
    bias="none",
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# trainable params: 2,621,440 || all params: 1,238,694,912 || trainable%: 0.2118

# 3. Prepare dataset
training_data = [
    {"instruction": "What is machine learning?",
     "response": "Machine learning is a branch of AI where systems learn from data..."},
    {"instruction": "Explain gradient descent",
     "response": "Gradient descent is an optimization algorithm that minimizes a loss function..."},
    # ... hundreds or thousands more
]

def format_instruction(example):
    return {
        "text": f"### Instruction:\n{example['instruction']}\n\n### Response:\n{example['response']}"
    }

dataset = Dataset.from_list(training_data).map(format_instruction)

# 4. Train with TRL's SFTTrainer
training_args = TrainingArguments(
    output_dir="./lora-finetuned",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,   # effective batch size = 4 × 4 = 16
    learning_rate=2e-4,              # higher than full FT since fewer params
    warmup_ratio=0.03,
    lr_scheduler_type="cosine",
    logging_steps=10,
    save_steps=100,
    fp16=True,                       # mixed precision training
    optim="paged_adamw_8bit",        # 8-bit optimizer: even less memory
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    tokenizer=tokenizer,
    max_seq_length=512,
    dataset_text_field="text",
)

trainer.train()
trainer.save_model("./lora-adapter")   # only saves LoRA weights (tiny file!)
```

---

## QLoRA — 4-bit Quantization + LoRA

QLoRA reduces memory further by quantizing the base model to 4-bit:

```python
from transformers import BitsAndBytesConfig

# 4-bit quantization config
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,               # load model in 4-bit
    bnb_4bit_quant_type="nf4",       # NF4 quantization (best for LLMs)
    bnb_4bit_compute_dtype=torch.float16,  # compute in fp16 (faster)
    bnb_4bit_use_double_quant=True,   # double quantization (more memory savings)
)

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-8B",      # 8B model
    quantization_config=bnb_config,
    device_map="auto"
)

# Memory usage:
# Full precision (FP32) 8B model: 32 GB
# FP16 8B model: 16 GB
# 4-bit 8B model (QLoRA): ~5 GB — fits on single consumer GPU!
```

### Deriving the Quantization Math

4-bit quantization works by dividing weights into small **blocks** (default
block size = 64) and, per block, mapping the continuous FP16 range down to
16 discrete levels (`2^4 = 16` for 4-bit). The core operation is **absmax
quantization**:

```
scale c = absmax(block) / (2^(k-1) - 1)          # k = bits per value

quantized_int  = round(w / c),  clipped to [-(2^(k-1)-1), 2^(k-1)-1]
dequantized(w) = quantized_int × c
```

For `k=4`: `2^(4-1) - 1 = 7`, so `c = absmax / 7`. The maximum possible
rounding error for any single weight is half the step size:

```
max_error = c / 2 = absmax / 14
```

**Worked example:** a block of 64 weights with `absmax = 0.08` (a typical
post-layernorm weight magnitude):
```
c = 0.08 / 7 = 0.011429
max_error = 0.011429 / 2 = 0.005714  →  ~7.1% relative error on the largest weight in the block,
                                          much smaller in absolute terms for weights near zero
```
This per-weight error is small, but it is applied to *every* weight in *every*
matrix multiplication across all 32 layers of a 7B model — the error doesn't
cancel out, it compounds through the forward pass (see the QLoRA failure mode
below for a case where this matters).

**Double quantization** shrinks the overhead of storing the scale constants
themselves. Each block needs its own FP32 scale (4 bytes). For a 7B model:

```
Total weights ≈ 7 × 10⁹
Number of 64-weight blocks = 7×10⁹ / 64 ≈ 109,375,000 blocks
Scale storage (FP32, 4 bytes/block) = 109,375,000 × 4 bytes ≈ 437.5 MB
```

That's nearly half a gigabyte just for the scale constants. Double
quantization re-quantizes those 109M scale values to 8-bit (1 byte each),
with a second-level FP32 scale applied per group of 256 first-level scales:

```
8-bit scale storage = 109,375,000 × 1 byte ≈ 109.4 MB
Second-level scales  = (109,375,000 / 256) × 4 bytes ≈ 1.7 MB
New total ≈ 111.1 MB

Savings = 437.5 MB − 111.1 MB ≈ 326 MB per 7B model
```
(The QLoRA paper reports ~3 GB saved on a 65B model — roughly 9× our 7B
number, consistent with `326 MB × 9 ≈ 2.9 GB`.)

### Worked Example — Full QLoRA Memory Budget for a 7B Model

Putting the quantization math together with LoRA training overhead, for a
7B model fine-tuned with `r=16` LoRA on all 7 linear layers (≈40M trainable
params, from the earlier derivation), batch size 4, sequence length 512,
and gradient checkpointing enabled:

```
Base model weights, 4-bit (3.5 GB) + double-quantized scales (~0.11 GB)
  + embeddings/norms kept at higher precision (~0.4-1 GB overhead)  ≈ 5.0 GB

LoRA adapter weights (40M params, FP16, 2 bytes)                    = 40e6 × 2B ≈ 0.08 GB
LoRA gradients (40M params, FP16)                                  = 40e6 × 2B ≈ 0.08 GB
Adam optimizer states (FP32, 8 bytes/param: momentum + variance)    = 40e6 × 8B ≈ 0.32 GB
  (paged 8-bit AdamW instead: ≈ 40e6 × 2B ≈ 0.08 GB)

Activations with gradient checkpointing (≈6 stored checkpoints
  instead of 32 full layers — see next section):
  full (no checkpointing): 32 layers × 4 × 512 × 4096 × 2B ≈ 537 MB
  checkpointed (6/32 of layers stored): ≈ 6/32 × 537 MB ≈ 100 MB = 0.10 GB
-----------------------------------------------------------------------
TOTAL ≈ 5.0 + 0.08 + 0.08 + 0.32 + 0.10 ≈ 5.6 GB
```

**5.6 GB fits comfortably on a single 16 GB (or even 8-12 GB) consumer GPU** —
this is the arithmetic behind why QLoRA made 7B fine-tuning possible on a
laptop-class GPU rather than requiring a data-center card.

---

## Loading and Using Fine-tuned Models

```python
from peft import PeftModel

# Load base model + LoRA adapter
base_model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-1B",
    torch_dtype=torch.float16,
    device_map="auto"
)
model = PeftModel.from_pretrained(base_model, "./lora-adapter")

# Or merge adapter into base model (for deployment, removes PEFT dependency)
model = model.merge_and_unload()   # merges B×A into W

# Generate text
def generate(instruction, max_new_tokens=256):
    prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response.split("### Response:\n")[1].strip()

print(generate("Explain what a transformer is"))
```

---

## Choosing LoRA Hyperparameters

```
RANK (r):
  8:   Minimal capacity, fastest, good for simple style transfer
  16:  Standard default — good balance (start here)
  32:  More capacity, better for complex tasks
  64:  High capacity, approaching full FT, use for hard tasks

ALPHA (lora_alpha):
  Scaling = alpha / rank. Common choices:
  alpha = 2×rank (e.g., r=16, alpha=32)
  alpha = rank (conservative, less aggressive updates)
  Start with alpha=2×rank.

TARGET MODULES:
  Minimum: q_proj, v_proj (attention query + value)
  Standard: q_proj, k_proj, v_proj, o_proj
  Maximum: all linear layers (gates, MLP too)
  More layers = more capacity = more memory

LEARNING RATE:
  LoRA: 1e-4 to 3e-4 (higher than full FT because fewer params update)
  
BATCH SIZE:
  Use gradient accumulation to simulate large batches on small GPU
  effective_batch = per_device_batch × gradient_accumulation_steps
  Target effective batch of 16-32
```

---

## Gradient Checkpointing — Trading Compute for Memory

Standard backpropagation must keep every intermediate activation in memory
until the backward pass uses it, because the backward pass needs each
layer's input to compute that layer's gradient. For `L` layers, memory for
activations grows as `O(L)`.

### Deriving the O(√L) Memory / +33% Compute Tradeoff

Let `F` = cost of one layer's forward pass, and assume backward costs
roughly `2F` (a standard rule of thumb: backward touches both the weight
gradient and the input gradient, each ~one forward-pass-worth of FLOPs).

**Without checkpointing:**
```
Compute per layer = F (forward) + 2F (backward) = 3F
Total compute = 3F × L
Memory = O(L)   (every layer's activation stored)
```

**With checkpointing:** store activations only at every `k`-th layer
("checkpoints"). During the backward pass, when a stored checkpoint isn't
directly available, re-run the forward pass for that segment of `k` layers
to reconstruct the needed activations, then run backward normally.

```
Memory = O(L / k)     — only L/k checkpoints held in memory
Extra compute = one additional forward pass over all L layers = F × L

Total compute = 3F×L (original) + F×L (recomputation) = 4F×L
Compute overhead = 4FL / 3FL = 4/3 → +33% more compute
```

Memory is minimized (for fixed compute overhead) by choosing
`k = √L`, which gives `O(L/k) = O(√L)` memory — the standard result cited
for gradient checkpointing.

### Worked Example — LLaMA-2-7B (32 layers)

```
k = √L = √32 ≈ 5.66 → round to 6 checkpoints

Memory reduction ≈ L / k = 32 / 6 ≈ 5.3× less activation memory
Compute overhead ≈ +33% (one extra forward pass worth of FLOPs)
```

Combined with the QLoRA memory budget above, this is exactly the ~537 MB →
~100 MB activation memory drop (a 5.37× reduction, matching the 32/6 ratio)
used in that worked example. The trade is almost always worth it during
fine-tuning: GPU memory is the hard constraint, wall-clock time is not.

---

## Preference Optimization: From RLHF to DPO

Instruction fine-tuning (SFT) teaches a model *what* to say. To teach it
*which of two responses is better* — the step used to align chat models
after SFT — you need preference data: pairs `(y_w, y_l)` where a human
labeled `y_w` ("winner") as preferred over `y_l` ("loser") for the same
prompt `x`.

### The Bradley-Terry Preference Model

The classic way to turn pairwise preferences into a probability is the
Bradley-Terry model, borrowed from competitive ranking (chess ratings, sports):

```
P(y_w ≻ y_l | x) = σ( r(x, y_w) − r(x, y_l) )
```

where `r(x,y)` is a scalar "reward" for response `y` given prompt `x`, and
`σ` is the logistic sigmoid. Classic RLHF trains a separate reward model to
maximize the log-likelihood of observed preferences:

```
L_RM = −E[ log σ( r(x, y_w) − r(x, y_l) ) ]
```

then runs PPO to maximize `E[r(x,y)]` subject to a KL penalty
`−β·KL(π_θ‖π_ref)` that keeps the policy from drifting too far from the
reference (SFT) model. This requires training and serving *three* models
(policy, reward model, reference model) plus an RL loop — expensive and
unstable.

### Deriving DPO — Removing the Reward Model and the RL Loop

**Step 1.** The KL-constrained reward-maximization objective has a known
closed-form optimal policy (a standard result from constrained optimization
/ the Gibbs distribution):
```
π*(y|x) = (1/Z(x)) · π_ref(y|x) · exp( r(x,y) / β )
```
where `Z(x) = Σ_y π_ref(y|x)·exp(r(x,y)/β)` is a normalizing constant that
depends only on `x`, not on `y`.

**Step 2.** Solve this equation for the reward, since we want to eliminate
`r` and express everything in terms of the policy:
```
π*(y|x) / π_ref(y|x) = (1/Z(x)) · exp( r(x,y) / β )
exp( r(x,y) / β ) = Z(x) · π*(y|x) / π_ref(y|x)
r(x,y) / β = log Z(x) + log( π*(y|x) / π_ref(y|x) )
r(x,y) = β·log( π*(y|x) / π_ref(y|x) ) + β·log Z(x)
```

**Step 3.** Substitute this expression for `r` into the Bradley-Terry
difference `r(x,y_w) − r(x,y_l)`. The `β·log Z(x)` term is identical for
both `y_w` and `y_l` (it only depends on `x`), so it **cancels exactly**:
```
r(x,y_w) − r(x,y_l) = β·log(π*(y_w|x)/π_ref(y_w|x)) − β·log(π*(y_l|x)/π_ref(y_l|x))
```

**Step 4.** Plug this back into the Bradley-Terry probability and take the
negative log-likelihood — this is the **DPO loss**:
```
L_DPO(π_θ) = −E[ log σ( β·log(π_θ(y_w|x)/π_ref(y_w|x)) − β·log(π_θ(y_l|x)/π_ref(y_l|x)) ) ]
```

No reward model, no RL rollout — just a classification-style loss computed
directly from log-probabilities of the policy and a frozen reference copy
of it, both of which you already have from the SFT checkpoint.

### Worked Numeric Example

For prompt `x`, suppose after some training steps:
```
log π_θ(y_w|x)   = −12.0     log π_ref(y_w|x) = −15.0     (chosen response: prob went UP)
log π_θ(y_l|x)   = −11.0     log π_ref(y_l|x) =  −8.0      (rejected response: prob went DOWN)
β = 0.1
```

```
term_w = β × (log π_θ(y_w|x) − log π_ref(y_w|x)) = 0.1 × (−12.0 − (−15.0)) = 0.1 × 3.0  =  0.30
term_l = β × (log π_θ(y_l|x) − log π_ref(y_l|x)) = 0.1 × (−11.0 − (−8.0))  = 0.1 × (−3.0) = −0.30

difference = term_w − term_l = 0.30 − (−0.30) = 0.60

σ(0.60) = 1 / (1 + e^(−0.60)) = 1 / (1 + 0.5488) = 1 / 1.5488 = 0.6457

L_DPO = −log(0.6457) = 0.4375 nats
```

Because the difference is positive (the model increasingly prefers `y_w`
over `y_l` relative to the reference), the loss is below `−log(0.5) = 0.693`
(the loss at chance level) — the model is being rewarded for correctly
separating the pair. If the model had moved the *wrong* direction (increased
probability of `y_l` more than `y_w`), the difference would go negative and
the loss would rise above 0.693.

---

## Summary

- Full fine-tuning LLMs = 100GB+ GPU RAM → impractical without multi-GPU clusters
- LoRA: add small B×A matrices to attention weights — only 0.1-1% of parameters trained
- QLoRA: 4-bit quantization + LoRA → 8B model fine-tuning on single consumer GPU (16GB)
- TRL + PEFT: HuggingFace libraries that make this 50 lines of code
- When to fine-tune: you have data, need behavior/style change, RAG isn't enough
- After fine-tuning: merge adapter into base model for clean deployment
- Gradient checkpointing trades ~33% more compute for O(√L) instead of O(L) activation memory
- DPO derives directly from the Bradley-Terry preference model — no separate reward model or RL loop needed to align a model on preference pairs

---

## Failure Modes & Production War Stories

### 1. Catastrophic Forgetting from Full Fine-tuning

A support-bot team full-fine-tuned LLaMA-2-7B for 5 epochs on 3,000 ticket
(instruction, response) pairs at `lr=2e-5`. Task accuracy on held-out tickets
looked great (91%), but the model started answering unrelated general
questions with templated ticket-closing language. **Diagnosis:** ran the
model against a general knowledge benchmark (MMLU) before and after
fine-tuning — score dropped from 45.3% to 29.8%, a 15.5-point collapse,
confirming the update had overwritten broad pretrained knowledge rather than
just adding a narrow skill. **Fix:** switched to LoRA `r=16` on
`q_proj`/`v_proj` only (freezing 99.8% of parameters). Post-fine-tuning MMLU
held at 44.1% (essentially unchanged) while task accuracy still reached 92%
— proof that constraining the update to a low-rank subspace is what
prevented the collapse, not just "using less data."

### 2. LoRA Rank Too Low → Underfitting

A team fine-tuned a 7B model for text-to-SQL generation against a 50-table
schema using `r=4` on attention only. Train loss plateaued at 1.8 after 3
epochs regardless of learning-rate tuning, and task accuracy capped at 61%.
**Diagnosis:** a plateauing *train* loss (not a train/val gap) that doesn't
respond to LR or epoch changes indicates a capacity ceiling, not an
optimization problem — the low-rank update literally cannot represent the
needed function. **Fix:** raised `r` from 4 to 32 and added
`gate_proj`/`up_proj`/`down_proj` to `target_modules`. Train loss dropped to
0.42 and accuracy rose to 89%, confirming rank was the bottleneck.

### 3. Learning Rate Too High → Loss Spike and Divergence

A LoRA run used `lr=1e-3` (roughly 10× the ordinary LoRA range of
`1e-4`-`3e-4`). Loss was stable at 1.2 through step 300, spiked to 8.7 by
step 340, and hit `NaN` by step 500. **Diagnosis:** logging gradient norms
alongside loss showed grad norm climbing past 500 in the same window the
loss spiked — a clear divergence signature, not a data problem. **Fix:**
dropped `lr` to `2e-4`, added `warmup_ratio=0.03` so the first steps ramp up
gradually, and added gradient clipping at `max_norm=1.0`. Training completed
32 clean, stable steps to a final loss of 0.61 on the re-run.

### 4. Overfitting on a Small Fine-tuning Dataset

Fine-tuning on only 200 examples for 10 epochs drove train loss to 0.05 by
epoch 6, while validation loss *rose* from 1.1 to 2.3 over the same epochs —
the classic train/val divergence signature of overfitting. **Diagnosis:**
beyond the loss curves, an exact-match check found 38% of the model's
generations on new prompts were near-identical to specific training
examples — the model had memorized rather than generalized. **Fix:** cut
training to 3 epochs, raised `lora_dropout` from 0.1 to 0.2, added early
stopping on validation loss, and collected 800 additional examples
(4× more data) before re-running.

### 5. QLoRA Quantization Error Compounding on a Reasoning Task

A team fine-tuned with `r=4` QLoRA (4-bit base model) for a math-word-problem
task. Accuracy on the GSM8K test set was 22%, versus 34% for the identical
LoRA config run against an FP16 (non-quantized) base model — a 12-point gap
that only showed up on this numerically-precise task, not on the team's
other, more style-oriented eval sets. **Diagnosis:** the per-weight
quantization error derived earlier (`≈ absmax/14` for 4-bit) is small per
weight but compounds across 32 layers of matrix multiplications; tasks that
depend on precise numeric computation are disproportionately sensitive to
this accumulated error, while style/format tasks are not. Ablating FP16 vs
4-bit at matched rank isolated quantization (not rank) as the cause. **Fix:**
raised LoRA rank to `r=32` to partially compensate, and for math-heavy
workloads switched the base model to 8-bit quantization instead of 4-bit —
accuracy recovered to 30%, trading some of QLoRA's memory savings for
numerical fidelity.

---

## Check Your Understanding — Q&A

### Q1. Why is LoRA applied to attention layers (q_proj, v_proj) rather than MLP layers?

**Answer:** Attention layers are where the model's "knowledge" about relationships between
tokens is stored. Task-specific adaptation primarily requires changing which tokens attend
to which — a low-rank modification to the attention weight projections captures this.
MLP layers (gate_proj, up_proj, down_proj) store more factual knowledge; modifying them
for style/task adaptation requires higher rank. In practice, applying LoRA to attention
layers only is usually sufficient and more memory-efficient. Adding MLP layers helps for
tasks requiring new factual knowledge.

---

### Q2. You need to fine-tune LLaMA-3-8B on a GPU with 16GB VRAM. How do you make this work?

**Answer:** Use QLoRA: (1) Load model in 4-bit precision (BitsAndBytesConfig with load_in_4bit=True)
→ 8B model takes ~5GB. (2) Apply LoRA with r=16 on q_proj and v_proj only →
~2M trainable params. (3) Train with fp16=True and paged_adamw_8bit optimizer
→ optimizer states use 8-bit instead of 32-bit. (4) Use small per-device batch (1-2)
with gradient_accumulation_steps=8-16 for effective larger batches. Total VRAM: ~8-12GB.

---

### Q3. After fine-tuning, your model follows instructions correctly but seems to have forgotten how to write coherent English. What happened?

**Answer:** Catastrophic forgetting from too-aggressive fine-tuning. Likely causes: (1) Learning
rate too high (wrecked the base model's language ability). (2) Training too long on a small dataset
(the model converged to your narrow dataset and lost general language patterns). (3) LoRA rank
too high combined with too many target modules (too many parameters updated, too aggressively).
Fix: lower learning rate (1e-5), add more general instruction-following examples alongside
your task-specific examples, reduce epochs, lower rank.

---

### Q4. Why is LoRA alpha=32 better than alpha=16 for rank r=16?

**Answer:** The scaling factor is alpha/rank. With r=16, alpha=16 → scaling=1.0 (LoRA update
unchanged). With alpha=32 → scaling=2.0 (LoRA updates scaled up by 2×). Higher alpha
means the LoRA adaptation has stronger influence relative to the frozen weights.
Too high → LoRA dominates, can overwrite pre-trained behavior. Too low → LoRA barely changes
anything. alpha = 2×rank (scaling=2.0) is a common default that provides enough influence
without being too aggressive. The right value is task-dependent — tune empirically.

---

## Interview-Level Drills

### D1. Derive the LoRA parameter count formula from scratch, and explain why rank matters mathematically.

**Answer:** A dense weight matrix `W` of shape `(d_out × d_in)` has
`N_full = d_out × d_in` free parameters. LoRA replaces the *update* `ΔW`
with the product `B×A` where `B` is `(d_out × r)` and `A` is `(r × d_in)` —
the shapes are forced by matrix-multiplication compatibility (inner
dimension `r` must match), and the product reconstructs a `(d_out × d_in)`
matrix. Counting the free parameters of `B` and `A` separately:
`N_lora = d_out×r + r×d_in = r×(d_out + d_in)`. For square matrices
(`d_in=d_out=d`), the reduction factor simplifies to `d/(2r)` — reduction is
*linear in d* and *inversely linear in r*. This means rank isn't just a
"capacity knob" in the abstract — it directly controls what fraction of the
full-rank update space is reachable. Too low an `r` caps the achievable rank
of `ΔW`, and if the true task-specific weight delta needs more directions of
variation than `r` allows, no amount of training will close the gap (this is
exactly the underfitting failure mode above, where `r=4` capped accuracy at
61% until raised to 32). Rank must be chosen relative to task complexity,
not just memory budget.

### D2. Why does full fine-tuning cause catastrophic forgetting but LoRA is comparatively resistant to it?

**Answer:** Full fine-tuning updates every one of the model's billions of
weights with unconstrained gradient steps — there's no mathematical
mechanism preventing the update from moving weights far from their
pretrained values in directions that erase general capabilities, especially
when the fine-tuning dataset is narrow (it only supplies gradient signal for
one distribution of inputs, so nothing pushes back on preserving broader
behavior). LoRA is structurally constrained: the frozen pretrained weights
`W` never move at all, and the *only* thing that changes is a rank-`r`
additive term `BA`. Since `r << d`, `BA` can only express `d/(2r)` times
fewer independent directions of change than a full update could — it is
mathematically incapable of rotating the model's behavior as far from its
starting point. This is the same mechanism that showed up in the war story
above: full FT of LLaMA-2-7B dropped MMLU by 15.5 points, while
LoRA `r=16` on the identical task held MMLU within 1.2 points of baseline.
The constraint that prevents forgetting is exactly the low-rank subspace
restriction, not "using less data" incidentally.

### D3. What's the first thing you'd check if fine-tuning loss doesn't decrease at all from step 1?

**Answer:** Check the learning rate and the loss-masking/label setup before
touching architecture. In order: (1) Confirm gradients are actually flowing
— for LoRA, verify `model.print_trainable_parameters()` shows a nonzero
trainable count (a mis-set `target_modules` list can silently produce zero
trainable LoRA parameters, so `get_peft_model` trains nothing). (2) Confirm
the learning rate isn't effectively zero after warmup scaling — with
`warmup_ratio=0.03` and few total steps, the warmup phase can eat the entire
run. (3) Check that the loss is computed only on the response tokens, not
the prompt tokens (`DataCollatorForCompletionOnlyLM` in TRL exists for this
reason) — if the loss includes prompt tokens the model is already good at,
the *average* loss can look artificially flat even while the target token
loss is moving. (4) Confirm tokenizer padding token is set correctly (LLaMA
has no default pad token — if unset, this throws an error or silently
corrupts batches). Only after ruling these out would rank or target module
choice be the next suspect.

### D4. What breaks when you fine-tune on a dataset with severe class imbalance (e.g. 95% negative / 5% positive for a classification-style instruction task)?

**Answer:** Cross-entropy loss is dominated by the majority class: with 95%
of examples labeled "negative," a model that always predicts "negative"
achieves 95% token-level accuracy and a low average loss without learning
anything about the minority class. Numerically, if the per-example loss for
correctly predicting the majority class is ~0.05 and for the (rare, harder)
minority class is ~2.0, the gradient contribution from minority examples is
`0.05 × 950 + 2.0 × 50 = 47.5 + 100 = 147.5` total — the majority class still
contributes a third of total gradient magnitude despite being 19× more
frequent, and with a small effective batch size, many batches may contain
*zero* minority examples, giving the model long stretches of gradient signal
that only reinforce the majority behavior. The practical fix is either (a)
oversample/duplicate minority-class examples so each batch has a more even
mix, (b) apply a class-weighted loss that multiplies the minority class loss
by roughly the inverse class frequency (here, ~19×) so its gradient
contribution matches the majority class, or (c) curate a more balanced
fine-tuning set rather than relying on the loss function to compensate.

### D5. Derive why gradient checkpointing achieves O(√L) memory and what determines the optimal checkpoint spacing.

**Answer:** Without checkpointing, activation memory is `O(L)` — one stored
activation per layer, since backward needs every layer's input. With
checkpointing at spacing `k` (store activations every `k` layers, recompute
the rest on demand during backward), stored memory becomes `O(L/k)`. The
recomputation itself costs one extra forward pass over all `L` layers,
i.e. constant *additional* compute of `F×L` regardless of `k` — so compute
overhead doesn't depend on the choice of `k`, but memory does: smaller `k`
means less recomputation *work per segment* but more checkpoints stored;
larger `k` means fewer checkpoints stored but a bigger single segment to
recompute per backward step (this affects peak memory during the
recomputation itself, not just steady-state storage). Setting `k=√L` balances
the number of stored checkpoints (`L/k`) against the size of each
recomputation segment (`k`) — both terms become `√L`, which is the point at
which neither dominates the other, giving `O(√L)` as the minimum achievable
memory for `O(L)` total recomputation compute. For LLaMA-2-7B's 32 layers,
`√32 ≈ 5.66`, so checkpointing roughly every 6 layers is close to optimal —
matching the concrete 5.3× memory reduction (32/6) computed earlier, at a
fixed ~33% compute overhead.

### D6. Walk through the DPO loss derivation from the Bradley-Terry model, and explain what happens numerically as β→0 or β→∞.

**Answer:** Bradley-Terry states `P(y_w≻y_l|x) = σ(r(x,y_w)-r(x,y_l))`. The
KL-constrained reward-maximization objective has a closed-form optimal
policy `π*(y|x) = (1/Z(x))·π_ref(y|x)·exp(r(x,y)/β)`; solving for the reward
gives `r(x,y) = β·log(π*(y|x)/π_ref(y|x)) + β·log Z(x)`. Substituting into
the Bradley-Terry difference `r(x,y_w)-r(x,y_l)` cancels the `β·log Z(x)`
term exactly (it depends only on `x`, identical for both terms), leaving
`β·[log(π_θ(y_w|x)/π_ref(y_w|x)) − log(π_θ(y_l|x)/π_ref(y_l|x))]` as the
sigmoid's argument — this is the DPO loss, computed entirely from
log-probability ratios with no reward model or RL rollout required.
Numerically: as `β→0`, the sigmoid's argument shrinks toward 0 regardless of
how large the log-probability-ratio differences are (they get multiplied by
a vanishing `β`), pushing every training pair's loss toward `-log(0.5)=0.693`
— the model receives almost no gradient signal, i.e. the KL constraint has
become so tight the policy is barred from moving away from `π_ref` at all.
As `β→∞`, `β` amplifies even tiny log-probability-ratio differences into a
huge sigmoid argument, saturating `σ` at 0 or 1 for nearly every pair —
the loss becomes hypersensitive to small differences and the effective
"trust region" around the reference policy disappears, risking large,
poorly-controlled policy updates from noisy preference labels. In practice
`β` is tuned in the 0.1-0.5 range specifically to sit between these two
extremes.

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
