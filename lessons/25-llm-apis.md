# Lesson 25 — LLM APIs: Building with Claude and OpenAI

## Goal
Master the LLM APIs — the practical tools for building AI-powered applications.
Everything from a chatbot to a document processing pipeline uses these APIs.

## Prerequisites
Lesson 22 — Prompt Engineering

## After This Lesson You Will Be Able To
- Build production-quality LLM-powered applications
- Use streaming, tool use, and structured outputs
- Implement prompt caching for cost efficiency
- Handle errors, retries, and rate limits correctly

---

## The Claude API — Setup

```python
# Installation
# pip install anthropic

import os
from anthropic import Anthropic

client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

# Basic message
response = client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=1024,
    messages=[
        {"role": "user", "content": "Explain backpropagation in 3 sentences."}
    ]
)

print(response.content[0].text)
print(f"\nTokens used: {response.usage.input_tokens} in, {response.usage.output_tokens} out")
```

---

## Messages Structure

```python
# Simple conversation
response = client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=2048,
    system="You are a Python expert. Be concise and precise.",   # persistent instructions
    messages=[
        {"role": "user",      "content": "What's a decorator?"},
        {"role": "assistant", "content": "A decorator is a function that wraps another function..."},
        {"role": "user",      "content": "Show me a practical example."},   # follow-up
    ]
)
```

---

## Streaming — Real-time Output

For long responses, stream tokens as they're generated:

```python
def stream_response(prompt, system=""):
    with client.messages.stream(
        model="claude-sonnet-4-6",
        max_tokens=2048,
        system=system,
        messages=[{"role": "user", "content": prompt}]
    ) as stream:
        full_response = ""
        for text in stream.text_stream:
            print(text, end="", flush=True)  # print each token as it arrives
            full_response += text
        print()  # newline at end

    return full_response

stream_response("Write a Python class for a binary search tree with insert and search.")
```

---

## Tool Use — Giving the LLM Tools

Tool use (function calling) lets the LLM call Python functions to gather information or take actions.

```python
import json

# Define tools the model can use
tools = [
    {
        "name": "get_weather",
        "description": "Get the current weather for a city",
        "input_schema": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "City name, e.g. 'London'"
                },
                "unit": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "Temperature unit"
                }
            },
            "required": ["city"]
        }
    },
    {
        "name": "search_database",
        "description": "Search the product database",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "max_results": {"type": "integer", "default": 5}
            },
            "required": ["query"]
        }
    }
]

# Mock implementations
def get_weather(city, unit="celsius"):
    return {"city": city, "temp": 22, "unit": unit, "condition": "sunny"}

def search_database(query, max_results=5):
    return {"results": [f"Product {i}: {query}" for i in range(max_results)]}

# Dispatch function calls
def execute_tool(tool_name, tool_input):
    if tool_name == "get_weather":
        return get_weather(**tool_input)
    elif tool_name == "search_database":
        return search_database(**tool_input)
    raise ValueError(f"Unknown tool: {tool_name}")

# Full tool use loop
def chat_with_tools(user_message):
    messages = [{"role": "user", "content": user_message}]

    while True:
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            tools=tools,
            messages=messages
        )

        if response.stop_reason == "end_turn":
            # Model is done
            return response.content[0].text

        if response.stop_reason == "tool_use":
            # Model wants to call one or more tools
            messages.append({"role": "assistant", "content": response.content})
            tool_results = []

            for block in response.content:
                if block.type == "tool_use":
                    result = execute_tool(block.name, block.input)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(result)
                    })

            messages.append({"role": "user", "content": tool_results})
            # Loop continues: model will process results and respond or call more tools

answer = chat_with_tools("What's the weather in Tokyo and Paris?")
print(answer)
```

---

## Structured JSON Output

```python
import json

def extract_entities(text):
    """Extract structured data from unstructured text."""
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=512,
        temperature=0,   # deterministic
        system="""Extract entities from text. Return valid JSON only.
No markdown, no explanation. Just the JSON object.""",
        messages=[{
            "role": "user",
            "content": f"""Extract all people, organizations, and dates from:

"{text}"

Return JSON with format:
{{"people": ["name1", "name2"], "organizations": ["org1"], "dates": ["date1"]}}"""
        }]
    )

    raw = response.content[0].text.strip()
    # Remove markdown code blocks if present
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    return json.loads(raw)

result = extract_entities("Tim Cook from Apple met Sundar Pichai from Google on March 15, 2024")
print(result)
# {'people': ['Tim Cook', 'Sundar Pichai'], 'organizations': ['Apple', 'Google'], 'dates': ['March 15, 2024']}
```

---

## Prompt Caching — Reduce Costs by 90%

For prompts with large repeated system instructions or context, caching saves cost.

```python
# Cache system prompt + large context
response = client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=1024,
    system=[
        {
            "type": "text",
            "text": """You are analyzing a large document. [Document content here...]""",
            "cache_control": {"type": "ephemeral"}   # cache this block
        }
    ],
    messages=[{"role": "user", "content": "Summarize section 3."}]
)

# First call: cache MISS — full cost
# Subsequent calls: cache HIT — 90% discount on cached tokens
print(f"Cache hits: {response.usage.cache_read_input_tokens}")
print(f"Cache miss: {response.usage.cache_creation_input_tokens}")
```

**When to use caching:**
- Large system prompts (>1000 tokens) that stay constant
- RAG context that's the same for many queries
- Long conversation history that's repeated each turn
- Processing many documents with the same instructions

---

## Error Handling and Retries

```python
import time
from anthropic import RateLimitError, APIStatusError, APIConnectionError

def robust_api_call(messages, max_retries=3, system=""):
    for attempt in range(max_retries):
        try:
            response = client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=1024,
                system=system,
                messages=messages
            )
            return response.content[0].text

        except RateLimitError:
            if attempt < max_retries - 1:
                wait_time = (2 ** attempt) * 5   # exponential backoff: 5s, 10s, 20s
                print(f"Rate limited. Waiting {wait_time}s...")
                time.sleep(wait_time)
            else:
                raise

        except APIConnectionError:
            if attempt < max_retries - 1:
                time.sleep(2)
            else:
                raise

        except APIStatusError as e:
            if e.status_code == 529:   # overloaded
                time.sleep(10)
            else:
                raise   # don't retry on 4xx errors

    raise Exception(f"All {max_retries} attempts failed")
```

---

## Batch Processing — Parallel API Calls

```python
import asyncio
from anthropic import AsyncAnthropic
import json

async_client = AsyncAnthropic()

async def process_single(text, semaphore):
    async with semaphore:   # limit concurrent requests
        response = await async_client.messages.create(
            model="claude-haiku-4-5-20251001",   # use cheaper model for batch
            max_tokens=256,
            temperature=0,
            messages=[{"role": "user",
                       "content": f"Classify sentiment as pos/neg/neutral: {text}"}]
        )
        return response.content[0].text.strip()

async def batch_process(texts, max_concurrent=5):
    semaphore = asyncio.Semaphore(max_concurrent)
    tasks = [process_single(text, semaphore) for text in texts]
    return await asyncio.gather(*tasks)

# Run batch
texts = ["Great product!", "Terrible service", "It's okay", ...]
results = asyncio.run(batch_process(texts, max_concurrent=5))
# Processes 5 texts in parallel → 5× faster than sequential
```

---

## Model Selection Guide

| Task | Model | Reason |
|---|---|---|
| Complex reasoning, coding | claude-sonnet-4-6 | Best quality |
| Fast, cheap, simple tasks | claude-haiku-4-5-20251001 | 10× cheaper |
| Most tasks | claude-sonnet-4-6 | Best value |
| OpenAI equivalent | gpt-4o | Comparable quality |
| Cheap OpenAI | gpt-4o-mini | 15× cheaper than gpt-4o |

---

## Summary

- Basic API: `client.messages.create(model, max_tokens, messages)`
- Always set temperature=0 for deterministic classification/extraction
- Streaming: use `.stream()` for long outputs to improve perceived latency
- Tool use: define tools schema, execute called tools, feed results back in a loop
- Prompt caching: mark large repeated blocks with `cache_control` → 90% cost reduction
- Error handling: retry with exponential backoff on rate limit errors
- Batch: use `asyncio` + `AsyncAnthropic` for parallel processing

---

## Check Your Understanding — Q&A

### Q1. You're processing 10,000 customer reviews for sentiment. How do you minimize cost and maximize speed?

**Answer:** (1) Use claude-haiku (cheapest, fast, sufficient for sentiment). (2) Use async batch
processing (asyncio.gather) with 5-10 concurrent requests. (3) Use prompt caching if the system
prompt/instructions are long. (4) Set max_tokens=50 (sentiment is short output). (5) Use the
Anthropic Batch API for massive workloads (50% discount, processes in 24hrs). Result: ~10× speed
vs sequential, ~70-90% cost reduction vs naive approach.

---

### Q2. The model keeps calling a tool in an infinite loop. What's happening?

**Answer:** The tool result isn't satisfying the model's information need, so it keeps calling it.
Causes: (1) Tool returns an error or empty result — model retries. (2) Tool schema says it
answers the question but the implementation doesn't actually help. (3) Model is confused about
when to stop. Fix: (1) Validate tool outputs and return clear error messages. (2) Add a max
iterations counter. (3) Add to system prompt: "If a tool call fails twice, explain what you
tried and ask the user for clarification instead of retrying."

---

### Q3. When would you use streaming vs non-streaming API calls?

**Answer:** Non-streaming: when you need the complete response before doing anything with it
(processing JSON, extracting entities, classification) — simpler code, easier error handling.
Streaming: user-facing interfaces where showing text progressively improves perceived latency
(chatbots, writing assistants), or very long outputs (>1000 tokens) where waiting is annoying.
Streaming adds complexity (must handle partial responses, can't parse JSON until complete),
so only use it when user experience requires it.

---

### Q4. Your application makes the same 500-token system prompt + 3000-token document context call repeatedly. How do you reduce costs?

**Answer:** Use prompt caching. Mark the system prompt and document context blocks with
`cache_control: {"type": "ephemeral"}`. The first call incurs full cost (cache creation).
Every subsequent call with the same cached blocks gets a 90% discount on those tokens.
For Claude claude-sonnet-4-6: 3500 tokens × 100 calls × $3/M without caching = $1.05.
With caching after first call: 3500 tokens × $0.30/M cache hit + 3500 × $3.75/M cache creation = ~$0.11.
Cost reduction: ~90%.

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
