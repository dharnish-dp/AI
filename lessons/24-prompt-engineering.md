# Lesson 24 — Prompt Engineering: The New Programming

## Goal
Master prompt engineering — the craft of getting reliable, high-quality outputs from LLMs.
This is a real skill: a good prompt can double model performance on a task.

## Prerequisites
Lesson 22 — LLM APIs

## After This Lesson You Will Be Able To
- Apply the core prompting techniques (few-shot, CoT, structured output)
- Write system prompts that constrain model behavior reliably
- Get structured JSON outputs from any LLM
- Debug prompt failures systematically

---

## Why Prompting Is a Real Skill

Same model, different prompts → dramatically different results:

```
BAD PROMPT:
  "Analyze this customer review"
  → vague, inconsistent output, different structure every time

GOOD PROMPT:
  "Analyze the following customer review. Return a JSON object with:
   - sentiment: "positive", "negative", or "neutral"
   - score: 1-10 satisfaction score
   - key_issue: the main problem or praise in one sentence
   - category: "shipping", "product_quality", "customer_service", or "other"
   
   Review: [TEXT]
   
   Return only the JSON object, no other text."
   → reliable, parseable, consistent output
```

---

## Core Prompting Techniques

### 1. Zero-Shot

Give the task with no examples. Works for well-defined tasks the model has seen in training.

```python
prompt = """Classify the sentiment of the following text as positive, negative, or neutral.

Text: "The battery life is amazing but the screen is dim."

Sentiment:"""

# Output: "Positive" (or "Mixed" — depends on model)
```

### 2. Few-Shot — The Most Reliable Technique

Provide 3–5 examples of input → output before your actual request.
Examples massively improve consistency and quality.

```python
prompt = """Classify customer support tickets into categories.

Examples:
Ticket: "My package hasn't arrived after 2 weeks"
Category: shipping_delay

Ticket: "The product stopped working after 3 days"
Category: product_defect

Ticket: "I was charged twice for my order"
Category: billing_error

Ticket: "The color is different from the website photo"
Category: product_mismatch

Now classify this ticket:
Ticket: "I ordered 5 items but only received 4"
Category:"""
```

**Why few-shot works:**
The model extracts the pattern from your examples and applies it.
More reliable than describing the pattern in words.

### 3. Chain-of-Thought (CoT) — For Reasoning Tasks

Add "Let's think step by step" or show reasoning examples.
Forces the model to reason before answering.

```python
# ZERO-SHOT CoT
prompt = """Q: A store buys 50 shirts for $15 each and sells them for $25 each.
If they sell 40 shirts, what is their profit?

Let's think step by step:"""
# → Model reasons: cost = 50×15=750, revenue = 40×25=1000, profit = 250

# FEW-SHOT CoT
prompt = """Q: Roger has 5 tennis balls. He buys 2 more cans of 3 balls.
How many tennis balls does he have now?

Reasoning: Roger starts with 5. He buys 2 cans × 3 balls = 6 new balls.
5 + 6 = 11 balls total.
Answer: 11

Q: The store had 20 apples. They received a shipment of 3 boxes, each with 8 apples.
A customer bought 15 apples. How many apples remain?

Reasoning:"""
# → Model follows the reasoning → answer format
```

### 4. Structured Output — Getting JSON Reliably

```python
import json
from anthropic import Anthropic

client = Anthropic()

def extract_structured_data(text):
    prompt = f"""Extract information from the following text and return a JSON object.

The JSON must have exactly these fields:
- name: person's full name (string)
- age: age as integer (null if not mentioned)
- occupation: job title (string, null if not mentioned)
- location: city or country (string, null if not mentioned)

Text: "{text}"

Return ONLY the JSON object, no markdown, no explanation:"""

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}]
    )

    raw = response.content[0].text.strip()
    return json.loads(raw)   # parse the JSON

result = extract_structured_data("Maria Chen, a 34-year-old software engineer from San Francisco, joined the team.")
print(result)
# {'name': 'Maria Chen', 'age': 34, 'occupation': 'software engineer', 'location': 'San Francisco'}
```

### 5. System Prompts — Setting Persistent Context

```python
response = client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=1024,
    system="""You are a Python code reviewer. When given code, you:
1. Identify bugs (explain clearly)
2. Point out performance issues
3. Suggest improvements with examples
4. Rate overall quality 1-10

Be direct and concise. No filler phrases like "Great code!" or "Certainly!"
Format as: BUGS | PERFORMANCE | IMPROVEMENTS | RATING""",
    messages=[{
        "role": "user",
        "content": "Review this code:\n```python\ndef find_duplicates(lst):\n    dupes = []\n    for i in range(len(lst)):\n        for j in range(len(lst)):\n            if lst[i] == lst[j] and i != j:\n                if lst[i] not in dupes:\n                    dupes.append(lst[i])\n    return dupes\n```"
    }]
)
```

---

## Prompt Structure Best Practices

```
EFFECTIVE PROMPT STRUCTURE:

1. ROLE (optional but powerful)
   "You are a senior data scientist who..."

2. CONTEXT
   Provide relevant background the model needs

3. TASK
   Clear, specific instruction — what exactly to do

4. FORMAT
   Specify output format explicitly
   Examples > description

5. CONSTRAINTS
   What NOT to do, what to limit
   "Return only X, no Y"

6. EXAMPLES (few-shot)
   3-5 input→output pairs

7. INPUT
   The actual data/text to process
```

---

## Common Prompt Mistakes and Fixes

### Mistake 1: Vague instructions

```
BAD:  "Write a summary"
GOOD: "Write a 3-sentence summary of the key points, suitable for an executive
       who has not read the document"
```

### Mistake 2: No output format specification

```
BAD:  "Extract the main entities from this text"
GOOD: "Extract entities and return a JSON array where each item has:
       {'entity': string, 'type': 'person'|'org'|'location', 'confidence': 0-1}
       Return only the JSON array."
```

### Mistake 3: Asking the model to do too many things at once

```
BAD:  "Analyze this document, write a summary, extract action items, assign priority,
       identify stakeholders, and suggest next steps"

GOOD: Use separate calls for each task, or structure output sections explicitly
```

### Mistake 4: Not handling edge cases

```python
# What if the model can't find what you're looking for?
# Tell it what to return:
prompt = """Extract the customer's email address from the text below.
If no email is present, return exactly: {"email": null}

Text: {text}

Return only a JSON object:"""
```

---

## Multi-turn Conversations

```python
client = Anthropic()

conversation_history = []

def chat(user_message):
    conversation_history.append({
        "role": "user",
        "content": user_message
    })

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        system="You are a helpful data analysis assistant.",
        messages=conversation_history
    )

    assistant_message = response.content[0].text
    conversation_history.append({
        "role": "assistant",
        "content": assistant_message
    })

    return assistant_message

# Multi-turn conversation
print(chat("I have a dataset of 10,000 customer transactions"))
print(chat("It has columns: date, customer_id, product, amount, category"))
print(chat("What are the top 3 analyses I should run first?"))
# Context is preserved — model remembers previous messages
```

---

## Temperature and Top-P — Controlling Randomness

```python
response = client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=512,
    temperature=0.0,   # deterministic — always same output for same input
    # temperature=1.0, # default — balanced creativity
    # temperature=2.0, # very creative/random (often incoherent for structured tasks)
    messages=[{"role": "user", "content": prompt}]
)
```

### Temperature Is Just Dividing the Softmax Input — Watch It Reshape a Distribution

This connects straight back to the softmax you saw in Lesson 04. The model always
produces the same raw logits for "what's the next token" — temperature only changes
what happens to them *before* softmax: `probs = softmax(logits / T)`.

```
Same 3 candidate next-tokens, same raw logits [2.0, 1.0, 0.1], three temperatures:

T=0.5 (logits/0.5 = [4.0, 2.0, 0.2]):   probs = [0.864, 0.117, 0.019]  ← sharper, more confident
T=1.0 (logits unchanged =[2.0, 1.0, 0.1]): probs = [0.659, 0.242, 0.099]  ← the "raw" distribution
T=2.0 (logits/2.0 = [1.0, 0.5, 0.05]):  probs = [0.502, 0.304, 0.194]  ← flatter, more random
```

Dividing by a small `T` (< 1) stretches the gaps between logits before they hit the
exponential in softmax, so the winner dominates even harder — pushed far enough
(`T → 0`), it converges to always picking the single highest-logit token, i.e.
deterministic. Dividing by a large `T` (> 1) compresses the gaps, so low-scoring
tokens get a real chance of being sampled — more "creative," more varied, occasionally
incoherent. It's the exact same softmax formula from Lesson 04, with one extra
division baked in before the exponentials.

```python
import numpy as np
def softmax_with_temp(logits, T):
    scaled = np.array(logits) / T
    exp = np.exp(scaled - scaled.max())
    return exp / exp.sum()

for T in [0.5, 1.0, 2.0]:
    print(f"T={T}:", softmax_with_temp([2.0, 1.0, 0.1], T).round(3))
    # T=0.5: [0.864 0.117 0.019]   T=1.0: [0.659 0.242 0.099]   T=2.0: [0.502 0.304 0.194]
```

**When to use which temperature:**

| Task | Temperature |
|---|---|
| JSON extraction, classification | 0.0 (deterministic) |
| Summarization, factual Q&A | 0.1–0.3 |
| Default assistant conversations | 0.7–1.0 |
| Creative writing, brainstorming | 1.0–1.5 |

---

## Summary

- Few-shot prompting > zero-shot for most tasks — provide 3-5 examples
- Chain-of-thought: add "think step by step" for reasoning tasks
- Always specify output format explicitly — JSON is best for programmatic use
- System prompts set behavior constraints that persist across the conversation
- Temperature = 0.0 for deterministic structured extraction, higher for creative tasks
- One task per call — don't overload a single prompt

---

## Check Your Understanding — Q&A

### Q1. You're extracting prices from receipts and the model sometimes returns "$12.50" and sometimes "12.50" and sometimes "twelve dollars and fifty cents". How do you fix this?

**Answer:** Specify the exact output format with examples:
"Return only the numeric price as a float, no currency symbol. If no price found, return null.
Examples: '5 items at $12.50 each' → 12.50  |  'free delivery' → null  |  'total: twenty dollars' → 20.00"
Few-shot examples are more reliable than description alone. Set temperature=0.0 for deterministic output.

---

### Q2. Why does chain-of-thought prompting improve performance on math and reasoning tasks?

**Answer:** LLMs generate text token by token. By forcing the model to write out reasoning
steps before the answer, it allocates "computation" (token generation) to the reasoning process.
Without CoT, the model must jump directly to the answer, which may require reasoning that
exceeds what the model can do in a single forward pass. The intermediate tokens serve as
working memory — the model reads its own reasoning and builds on it. This is especially
powerful for multi-step problems where each step depends on previous results.

---

### Q3. Your prompt works great in development but gives inconsistent results in production. What might be different?

**Answer:** (1) Temperature — if not explicitly set to 0.0, randomness varies outputs.
(2) Different model versions (production vs dev may use different model IDs). (3) Input
variation — your dev test cases may not cover edge cases that appear in production.
(4) Token limits — longer production inputs may get truncated, losing important context.
(5) Concurrent requests — model non-determinism under load. Fix: set temperature=0, test
on diverse inputs, add output validation and retry logic for malformed responses.

---

### Q4. What's the difference between a system prompt and a user prompt?

**Answer:** The system prompt is persistent context/instructions set by the developer that
the model always follows, separate from the actual conversation. It sets role, constraints,
output format, and behavioral guardrails. The user prompt is the actual request or input
in the conversation. Models are trained to follow system prompt instructions more rigidly —
it's harder for user inputs to override system prompt constraints. Use system prompts for
behavioral rules that should always apply; use user prompts for the actual task input.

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
