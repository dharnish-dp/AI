# Lesson 22 — LLM APIs: Building with Claude and OpenAI

## Goal
Master the LLM APIs — the practical tools for building AI-powered applications.
Everything from a chatbot to a document processing pipeline uses these APIs.

## Prerequisites
Lesson 21 — Embeddings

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

## Token Cost Math — Deriving the Bill

Every API call has a dollar cost you can compute exactly before you ever look at a bill. The formula:

```
cost = (input_tokens  / 1,000,000) × input_price_per_million
     + (output_tokens / 1,000,000) × output_price_per_million
```

Anthropic (and every major LLM provider) prices input and output tokens separately — output tokens
cost 4–5× more than input tokens because generating text requires one forward pass *per output
token*, while input tokens are processed once in a single batched pass. For Claude Sonnet 4.6 /
Claude Sonnet 5: **$3.00 per million input tokens, $15.00 per million output tokens.**

### Worked example — one request

A typical customer-support prompt: ~500 input tokens (system-prompt fragment + user question),
~200 output tokens (a short answer). Compute the exact cost, step by step:

```
cost_input  = (500 / 1,000,000) × $3.00   = 0.0005 × $3.00  = $0.0015
cost_output = (200 / 1,000,000) × $15.00  = 0.0002 × $15.00 = $0.0030
cost_total  = $0.0015 + $0.0030 = $0.0045   (0.45 cents per request)
```

### Scaling to production volume

Scale that same request to 10,000 requests/day — a modest production workload:

```
daily_cost   = 10,000 × $0.0045     = $45.00 / day
monthly_cost = $45.00 × 30 days     = $1,350.00 / month
annual_cost  = $1,350.00 × 12       = $16,200.00 / year
```

```python
def request_cost(input_tokens, output_tokens, price_in=3.00, price_out=15.00):
    """price_in / price_out are $ per million tokens."""
    return (input_tokens / 1_000_000) * price_in + (output_tokens / 1_000_000) * price_out

per_request = request_cost(500, 200)          # $0.0045
daily       = per_request * 10_000            # $45.00
monthly     = daily * 30                      # $1,350.00
print(f"${per_request:.4f}/req  ${daily:.2f}/day  ${monthly:.2f}/month")
```

The lesson: **output tokens dominate cost on chatty responses.** Cutting average output length from
200 to 100 tokens halves `cost_output` — a meaningful chunk of the $0.0045/request total, since output
already contributes 2× as much as input at this length ratio ($0.003 vs $0.0015).

### Harder case — the same workload WITH prompt caching

Add a 2,000-token system prompt (product documentation) that's identical across requests, cached at a
90% hit rate — input is now 2,000 (system, cached) + 500 (per-request question) tokens; output stays
200 tokens.

**Cache pricing:** a cache *write* costs 1.25× the base input price (5-minute TTL); a cache *read*
costs 0.1× the base input price. For Sonnet: write = $3.00 × 1.25 = **$3.75/M**, read = $3.00 × 0.1 =
**$0.30/M**.

```
Cache MISS (write) request cost:
  system (write) = (2,000 / 1e6) × $3.75  = $0.00750
  question       = (500   / 1e6) × $3.00  = $0.00150
  output         = (200   / 1e6) × $15.00 = $0.00300
  total_miss = $0.01200

Cache HIT (read) request cost:
  system (read)  = (2,000 / 1e6) × $0.30  = $0.00060
  question       = (500   / 1e6) × $3.00  = $0.00150
  output         = (200   / 1e6) × $15.00 = $0.00300
  total_hit  = $0.00510
```

**Blended effective cost per request at 90% hit rate:**

```
blended = 0.90 × $0.00510 + 0.10 × $0.01200
        = $0.00459 + $0.00120
        = $0.00579   per request
```

Compare to sending the full 2,500-token prefix uncached every time —
`(2500/1e6)×$3.00 + (200/1e6)×$15.00 = $0.0075 + $0.003 = $0.0105` — caching at a 90% hit rate cuts
cost from $0.0105 to $0.00579, a **44.9% reduction**, not the naive "90% discount" headline number.
The discount only applies to the *cached portion* of tokens — the per-request question tokens and
the output tokens are never discounted.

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

## Latency Math — TTFT, Streaming vs Non-Streaming

Total request latency decomposes into two additive terms:

```
total_latency = time_to_first_token (TTFT) + (output_tokens × inter_token_latency)
```

`TTFT` is the time from sending the request to the first generated token arriving — dominated by
queueing, prompt processing (a single forward pass over the whole input), and — on a thinking model —
however long the model reasons before it starts emitting visible output. `inter_token_latency` (ITL)
is the marginal time per additional output token once generation has started.

### Worked example

Assume TTFT = 800ms and ITL = 25ms/token (typical Sonnet-class figures under normal load), generating
the same 200-token answer from the cost example above:

```
total_latency = 800ms + (200 tokens × 25ms/token)
              = 800ms + 5,000ms
              = 5,800ms  (5.8 seconds)
```

This total is **the same number** whether you stream or not — streaming doesn't make the model
faster, it changes *when the user perceives content*.

### Streaming vs non-streaming — perceived latency

- **Non-streaming:** the client blocks until the entire 5.8s response is generated, then receives it
  all at once. Perceived wait = `total_latency` = 5.8s.
- **Streaming:** the client receives the first token at `TTFT` = 0.8s and can start rendering
  immediately; the full response still takes 5.8s to *finish*, but the user starts reading 5 seconds
  earlier than with non-streaming.

```
perceived_latency_saved_by_streaming = total_latency - TTFT
                                      = 5,800ms - 800ms = 5,000ms  (5 seconds)
```

**When to use which:**
- **Stream** for anything user-facing (chat UIs, writing assistants) or with `max_tokens` above
  ~16K, where the SDK's non-streaming path risks an HTTP timeout entirely.
- **Don't stream** when you need the complete, parseable response before doing anything with it —
  structured JSON extraction, classification, or any downstream code that calls `json.loads()` on the
  output. Partial JSON isn't valid JSON; streaming adds complexity (buffering, re-assembly) for zero
  benefit in that case.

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

### Harder Derivation — Amortizing a Cached Prefix Across N Requests

Caching has a fixed write cost (1.25×) but only pays off once you *read* the cache on subsequent
requests (0.1×). For a prefix of `P` tokens shared across `N` requests, compare the two strategies:

```
cost_without_cache = N × (P / 1e6) × price_in
cost_with_cache     = 1 × (P / 1e6) × price_write   +   (N - 1) × (P / 1e6) × price_read
```

Setting these equal and solving for the break-even `N` — the point where caching starts saving
money:

```
N × price_in = price_write + (N - 1) × price_read
N × price_in − (N − 1) × price_read = price_write
N × (price_in − price_read) = price_write − price_read
N = (price_write − price_read) / (price_in − price_read)
```

**5-minute TTL** (`price_write = $3.75/M`, `price_read = $0.30/M`, `price_in = $3.00/M`):

```
N = (3.75 − 0.30) / (3.00 − 0.30) = 3.45 / 2.70 = 1.28  →  round up to 2 requests
```

Caching a 5-minute-TTL prefix breaks even at just **2 requests** — after the very first re-use, you're
already saving money.

**1-hour TTL** (`price_write = $6.00/M` — 2× base — `price_read = $0.30/M`, `price_in = $3.00/M`):

```
N = (6.00 − 0.30) / (3.00 − 0.30) = 5.70 / 2.70 = 2.11  →  round up to 3 requests
```

The 1-hour TTL costs more to write (2× vs 1.25×), so it needs **3 requests** to break even instead of
2 — but it survives idle gaps up to an hour, where the 5-minute TTL would silently expire and force a
re-write. Use 1-hour TTL when your request rate is bursty with gaps longer than 5 minutes but shorter
than an hour; use 5-minute TTL for tight request loops (agentic tool-calling turns, back-to-back chat
messages).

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

## Throughput & Concurrency — Little's Law and Rate Limits

Two related questions every production system needs answered: *how many requests/sec can I sustain?*
and *how many concurrent in-flight requests do I need capacity for?* Both derive from **Little's
Law**: `L = λW`, where `L` is the average number of requests in the system (concurrency), `λ`
(lambda) is the arrival rate (throughput, requests/sec), and `W` is the average time each request
spends in the system (latency).

### Deriving required concurrency from a throughput target

You need to sustain **λ = 20 requests/sec**, and average request latency (from the Latency Math
section) is **W = 5.8 seconds**. How many concurrent in-flight requests must your worker pool /
connection pool support?

```
L = λ × W = 20 req/s × 5.8 s = 116 concurrent requests
```

If your HTTP client, thread pool, or async semaphore caps concurrency below 116, you cannot sustain
20 req/s no matter how much you retry — requests queue and effective throughput drops below target.
This is exactly why the batch-processing example above uses `asyncio.Semaphore(max_concurrent)`: the
semaphore *is* the `L` term, and if it's set too low relative to your measured latency, you silently
throttle yourself well below what the API's rate limit would actually allow.

### Deriving sustainable throughput from a token-per-minute (TPM) rate limit

Anthropic (like all providers) rate-limits by tokens-per-minute, not just requests-per-minute. Say
your tier's limit is **400,000 TPM** (combined input + output), and your average request uses 500
input + 200 output = 700 tokens total (from the cost example above).

```
max_requests_per_minute = TPM_limit / avg_tokens_per_request
                         = 400,000 / 700
                         ≈ 571 requests/minute

max_requests_per_second = 571 / 60 ≈ 9.52 req/s
```

That's your **hard ceiling** — no amount of concurrency or retrying pushes throughput past ~9.52 req/s
once you're TPM-limited, because the limit is denominated in tokens consumed per wall-clock minute,
not in open connections. Combine this with Little's Law to size your worker pool for the *achievable*
throughput, not an aspirational one:

```
L = λ × W = 9.52 req/s × 5.8 s ≈ 55.2 concurrent requests
```

Setting `max_concurrent` in your semaphore to ~55 (not 116, which assumed the higher 20 req/s target)
matches your pool size to what the rate limit actually permits — anything higher just produces 429s
that your retry logic then has to absorb.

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

## Failure Modes & Production War Stories

### War Story 1 — Rate-limit cascade (429s) under bursty traffic

**Scenario:** A service normally runs at 50 req/s (well under its 100 req/s tier limit). A marketing
email drives a 30-second spike to 200 req/s. The API starts returning `429 rate_limit_error` for
every request above the limit.

**Root cause:** Traffic burst exceeded the provisioned rate limit; naive retry-immediately logic on
every failed request re-submits instantly, which — because the limit hasn't reset — fails again,
producing a second wave of retries stacked on top of new incoming traffic (thundering herd).

**Diagnosis:** Check response headers on the 429s — `retry-after` tells you exactly how long to wait;
`x-ratelimit-remaining-*` shows how close to zero the quota was. If retries aren't respecting
`retry-after` and are firing on a fixed short interval instead, that's the smoking gun.

**Fix — exponential backoff with jitter.** Derive the retry timeline for `base_delay = 1s`, backoff
factor 2, capped at 4 retries:

```
attempt 1 (immediate) → fails → wait ~1s  (± jitter)
attempt 2             → fails → wait ~2s  (± jitter)
attempt 3             → fails → wait ~4s  (± jitter)
attempt 4             → fails → wait ~8s  (± jitter)
total worst-case wait before giving up ≈ 1+2+4+8 = 15 seconds
```

Without jitter, every client rate-limited at the same instant retries at *exactly* the same future
instants (1s, 2s, 4s, 8s later) — recreating the same traffic spike on a delay, forever. Adding random
jitter (`delay = base × 2**attempt + uniform(0, base)`) spreads retries across a window instead of a
point, so the retry wave smooths into base traffic instead of re-triggering the limit. The Anthropic
SDK does this automatically (default `max_retries=2`); the war story is what happens when a
hand-rolled retry loop (like `robust_api_call` above) doesn't jitter.

### War Story 2 — Timeout cascades in multi-call agent chains

**Scenario:** An agent chains 5 sequential tool-calling turns to answer one user question, each turn
averaging 5.8s latency (baseline = 29s total). The client sets a 10s per-call timeout — safe most of
the time — but one turn runs a harder-than-usual sub-question and takes 12s. The timeout fires, and
the client retries the *entire 5-call chain* from turn 1, because there's no mid-chain checkpointing.

**Root cause:** No per-turn checkpointing in the retry logic — restarting the whole agentic loop
instead of resuming from the last successful turn — combined with a per-call timeout set below the
actual p99 latency of one call in the chain.

**Cost of the failure, derived:**

```
baseline (all 5 turns succeed)                    = 5 × 5.8s = 29.0s
failed attempt (times out at 10s, no answer)       = 10.0s
full chain retry from scratch                      = 29.0s
total                                              = 10.0 + 29.0 = 39.0s

extra latency vs baseline = 39.0 − 29.0 = 10.0s → a 34% latency increase from ONE flaky call
```

**Fix:** set per-call timeouts above your measured p99 (not average) latency for that call type;
checkpoint agent state after each successful turn so a retry resumes from the failure point, not turn
1; and if any turn uses `effort: "xhigh"`/`"max"`, budget its timeout separately — those settings can
legitimately take much longer than a `low`/`medium` call.

### War Story 3 — Streaming connection drops losing partial output

**Scenario:** A user's chatbot session is mid-stream — 150 of an expected 200 output tokens have
already arrived client-side — when their WiFi drops for two seconds. The SSE connection closes. The
client has no partial-output recovery: it discards everything and re-sends the *entire* request from
scratch.

**Root cause:** no buffering/resume strategy for streamed content; the client's retry path re-issues
the full prompt instead of continuing from where the stream broke.

**Cost, derived:** the original request already cost `$0.0045` (500 in / 200 out, from the cost
section) even though only 75% of the output was actually delivered before the drop. Re-sending the
whole request from scratch doubles the spend for that turn (`2 × $0.0045 = $0.009`), and adds a full
fresh `TTFT + 200×ITL = 5.8s` on top of the 75%-complete `800ms + 150×25ms = 4.55s` already spent
before the drop — **9.35 seconds of wasted latency and 2× cost for one dropped connection.**

**Fix:** on reconnect, don't replay the full prompt — either (a) keep the partial text client-side and
prompt the model to continue from it (cheaper, but risks a seam where the continuation doesn't match
voice/formatting exactly), or (b) use a resumable-stream primitive where available, so the server
replays only what the client missed instead of re-generating it. At minimum, buffer and persist
partial output as it streams so a drop never means total data loss — 150 good tokens is not the same
failure as 0 good tokens.

### War Story 4 — Context window overflow silently truncating the system prompt

**Scenario:** A long-running chat session keeps appending full history to `messages` every turn (as
shown in the Messages Structure section). Nobody set a compaction or truncation strategy. After
several hundred turns, requests start silently dropping the earliest messages — including, in one
incident, the *system prompt itself* — and the assistant starts ignoring instructions that had worked
flawlessly for the first 300 turns.

**Root cause:** the context window is finite (200K tokens for Sonnet 4.6/Sonnet 5); resending
unbounded history grows the prompt every turn until it exceeds the window, and a naive "just keep
appending" truncation strategy that trims from the front without protecting the system prompt drops
instructions the model actually needed.

**Diagnosis, derived.** With a 2,000-token system prompt and each turn contributing roughly 500 tokens
of history (user + assistant), token count grows linearly with turn number `n`:

```
tokens(n) = 2,000 + 500n
```

Solve for the turn at which this crosses the 200,000-token window:

```
200,000 = 2,000 + 500n
n = (200,000 − 2,000) / 500 = 396
```

**At turn 396, this conversation exceeds the context window** — and if the truncation strategy
naively drops the oldest messages first without pinning the system prompt, it's gone by then too.

**Fix:** use server-side compaction (beta `compact-2026-01-12` on supporting models) so early context
gets summarized rather than dropped, or client-side: always pin the system prompt as immutable, and
truncate/summarize only the middle of the conversation (oldest non-system turns first), never the
instructions.

### War Story 5 — Cost blowup from unbounded conversation history growth

**Scenario:** Same unbounded-history pattern as War Story 4, examined from the cost angle instead of
the correctness angle. Because full history is resent every turn, **input token cost grows roughly
quadratically with conversation length**, not linearly — turn `k` doesn't just cost for its own 500
tokens, it re-pays for every prior turn's tokens too.

**Derivation.** Turn `k`'s input token count is `2,000 + 500k` (system + all history so far); its
input cost is `(2,000 + 500k)/1e6 × $3.00`. Summing over `k = 1..N` turns is an arithmetic series:

```
total_input_tokens(N) = N × 2,000 + 500 × (N(N+1)/2)
```

For a 100-turn conversation (`N = 100`):

```
total_input_tokens(100) = 100 × 2,000 + 500 × (100 × 101 / 2)
                        = 200,000 + 500 × 5,050
                        = 200,000 + 2,525,000
                        = 2,725,000 tokens

cost_input  = (2,725,000 / 1e6) × $3.00  = $8.175
cost_output = (100 × 200 / 1e6) × $15.00 = (20,000/1e6) × $15.00 = $0.30
total_cost_for_this_conversation = $8.175 + $0.30 = $8.475
```

Compare to a version of the same conversation that caps context at the last 10 turns (via compaction
or sliding-window truncation, with the 2,000-token system prefix hitting cache reads instead of full
price each turn): input tokens per turn plateau around `2,000 + 500×10 = 7,000` instead of climbing to
nearly 52,000 by turn 100. Rough total for the capped version: ~100 turns × 7,000 tokens × $3/1e6 ≈
$2.10 input, plus the $0.30 output — **≈$2.40 total, a 72% reduction** versus the unbounded $8.475 for
the *same 100-turn conversation*. The quadratic-vs-linear growth gap only widens as conversations get
longer — at 1,000 turns the unbounded version costs roughly 100× more than at 100 turns (quadratic),
while the capped version costs only ~10× more (linear in turn count, since cost per turn is now
constant).

---

## Summary

- Basic API: `client.messages.create(model, max_tokens, messages)`
- Always set temperature=0 for deterministic classification/extraction
- Streaming: use `.stream()` for long outputs to improve perceived latency
- Tool use: define tools schema, execute called tools, feed results back in a loop
- Prompt caching: mark large repeated blocks with `cache_control` → up to ~90% discount on the cached portion
- Error handling: retry with exponential backoff (+ jitter) on rate limit errors
- Batch: use `asyncio` + `AsyncAnthropic` for parallel processing
- Cost = `(input_tokens/1e6)×price_in + (output_tokens/1e6)×price_out`; output tokens dominate cost on chatty responses
- Latency = `TTFT + output_tokens×inter_token_latency`; streaming changes *perceived* latency, not the total
- Throughput and required concurrency derive from Little's Law: `L = λW` — size worker pools from measured latency, not guesswork
- Unbounded conversation history makes cost grow quadratically with turn count — cap context or compact it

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

## Interview-Level Drills

These are the kind of questions an ML systems interview asks when it wants to see whether you
actually understand cost/latency tradeoffs, not just API syntax. Full model answers below.

### Drill 1. Derive the total latency for a streamed vs non-streamed response, and explain when each is better.

**Answer:** `total_latency = TTFT + output_tokens × inter_token_latency` — this total is identical
whether you stream or not, because it's determined by how long the model takes to generate the
tokens, not by the transport. What differs is *when the client can start using the output*: streaming
surfaces the first token at `TTFT` (e.g. 800ms) and lets the client render incrementally through the
full `total_latency` (e.g. 5.8s for 200 output tokens at TTFT=800ms, ITL=25ms/token); non-streaming
blocks the client until the entire response is ready, so perceived wait equals the full
`total_latency`. Use streaming for user-facing surfaces (chat, writing assistants) where perceived
responsiveness matters and for any response near/above the `max_tokens` threshold where non-streaming
risks an HTTP timeout. Use non-streaming when the caller needs the complete, parseable response
before acting on it — structured JSON extraction or classification, where a partial stream is useless
because `json.loads()` on partial JSON just throws.

### Drill 2. API costs 3x overnight with no code deploy. What's the first thing you check?

**Answer:** In order of likelihood and check-cost: (1) **Cache hit rate** — pull
`usage.cache_read_input_tokens` across recent requests; if it dropped to near-zero, a silent cache
invalidator crept in (a timestamp or UUID landed in the system prompt, tool definitions changed, or
someone edited the top-level `system` field instead of appending a mid-conversation system message).
(2) **Conversation history growth** — check average `input_tokens` per request over time; if it's
climbing, unbounded history resend is the culprit (see War Story 5's quadratic-growth derivation) —
this looks like "cost is up" but is really "average request got bigger." (3) **Retry storms** — check
request volume vs. successful-response volume; a spike in 429s/5xx errors with retries re-billing
failed attempts inflates total spend without inflating "useful" throughput. (4) **Silent model or
config change** — verify nobody bumped `effort` to `"xhigh"`/`"max"` or switched from Haiku to
Sonnet/Opus in a shared config; effort and model tier both directly multiply token spend and
generation time. (5) Only after ruling those out, suspect genuine traffic growth.

### Drill 3. Derive the effective requests/sec your system can sustain under a token-per-minute (TPM) rate limit.

**Answer:** `max_req_per_min = TPM_limit / avg_tokens_per_request`, then divide by 60 for req/sec.
Worked example: TPM limit 400,000, average request = 700 tokens (500 in + 200 out) →
`400,000 / 700 ≈ 571 req/min ≈ 9.52 req/s`. This is a hard ceiling independent of concurrency or retry
logic — pushing more concurrent connections at a TPM-limited endpoint just produces more 429s, it
doesn't raise the ceiling. To actually raise it you need a higher-tier rate limit, a
smaller-average-token workload (shorter prompts, capped `max_tokens`), or to move some traffic to a
separate rate-limit pool (some model tiers draw from entirely separate TPM buckets).

### Drill 4. Why does retrying with exponential backoff avoid the thundering herd problem — derive the expected retry timeline?

**Answer:** Without backoff, every client that fails at the same instant (e.g. all hit a rate limit
during a burst) retries immediately, fails again for the same reason, and retries again — in
lockstep, regenerating the exact spike that caused the failure, forever. Exponential backoff (`delay =
base × 2^attempt`) spaces out each client's own retries — attempt 1 at ~1s, attempt 2 at ~2s, attempt
3 at ~4s, attempt 4 at ~8s, total worst-case wait ≈15s across 4 attempts — but *without jitter* it's
still lockstep across clients, because every client computes the identical delay sequence and they all
started failing at the same instant. Adding random jitter (`delay = base × 2^attempt + uniform(0,
base)`) decorrelates clients: each one's retry lands at a slightly different point in the exponential
window, so aggregate retry traffic spreads into a smooth curve instead of stacking into discrete
re-spikes. The SDK's built-in retry logic (`max_retries`, default backoff + jitter) exists precisely so
you don't have to derive and implement this yourself.

### Drill 5. Derive the break-even number of requests for prompt caching to pay off, for both 5-minute and 1-hour TTL.

**Answer:** Set `cost_without_cache = cost_with_cache` and solve for N:
`N = (price_write − price_read) / (price_in − price_read)`. For 5-minute TTL (write=1.25×, read=0.1×
base price): `N = (3.75−0.30)/(3.00−0.30) = 1.28 → 2 requests` — caching pays off almost immediately.
For 1-hour TTL (write=2× base): `N = (6.00−0.30)/(3.00−0.30) = 2.11 → 3 requests` — one more request
needed to break even, because the write premium is higher, but the cache survives gaps up to an hour
instead of expiring after 5 minutes. Choose based on your actual request cadence: tight loops (agentic
tool-calling, back-to-back chat turns) favor 5-minute TTL; bursty traffic with longer idle gaps favors
1-hour TTL despite its higher break-even.

### Drill 6. Given Little's Law (`L = λW`), your service must sustain 20 req/s at 6s average latency. How many concurrent in-flight requests must your worker pool support?

**Answer:** `L = λW = 20 req/s × 6s = 120 concurrent requests`. Your connection pool, thread pool, or
async semaphore must support at least 120 concurrent in-flight requests to sustain that throughput —
anything less and requests queue, average latency rises above 6s, and effective throughput drops
below 20 req/s regardless of what the rate limit would otherwise allow. This is the same reasoning
that sizes `asyncio.Semaphore(max_concurrent)` in the batch-processing pattern: the semaphore value
should be derived from your target throughput and measured latency, not picked arbitrarily.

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
