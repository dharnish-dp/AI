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

## Summary

- Full fine-tuning LLMs = 100GB+ GPU RAM → impractical without multi-GPU clusters
- LoRA: add small B×A matrices to attention weights — only 0.1-1% of parameters trained
- QLoRA: 4-bit quantization + LoRA → 8B model fine-tuning on single consumer GPU (16GB)
- TRL + PEFT: HuggingFace libraries that make this 50 lines of code
- When to fine-tune: you have data, need behavior/style change, RAG isn't enough
- After fine-tuning: merge adapter into base model for clean deployment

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
