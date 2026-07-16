# Lesson 20 — Pre-training & Fine-tuning: Transfer Learning at Scale

## Goal
Understand why pre-training on massive text corpora produces general-purpose
models and how fine-tuning adapts them to specific tasks efficiently.

## Prerequisites
Lesson 19 — Transformers

## After This Lesson You Will Be Able To
- Explain what a language model learns during pre-training
- Fine-tune a BERT or GPT model on custom datasets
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

## Summary

- Pre-training forces models to compress all language patterns into weights
- Fine-tuning adapts pre-trained models to specific tasks with much less data
- Use lr=1e-5 to 5e-5 for fine-tuning (preserve pre-trained features)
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
