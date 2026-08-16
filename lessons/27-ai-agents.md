# Lesson 27 — AI Agents: Tool Use, Memory, and Planning

## Goal
Build AI agents that can reason, use tools, remember context, and complete
multi-step tasks autonomously. Agents are the cutting edge of practical AI.

## Prerequisites
Lesson 22 — LLM APIs, Lesson 24 — Prompt Engineering

## After This Lesson You Will Be Able To
- Implement a ReAct agent from scratch
- Give agents memory (short-term and long-term)
- Build a research agent that can search the web and produce reports
- Understand when agents work and when they fail

---

## What Is an AI Agent?

A regular LLM call: input → output (one step).
An AI agent: input → planning → multiple actions → observation → more actions → final output.

```
USER: "Research the top 5 Python web frameworks and compare them"

AGENT LOOP:
  Think: "I need to research 5 frameworks. Let me start with FastAPI."
  Act:   search_web("FastAPI Python framework")
  Observe: [search results]
  Think: "Got FastAPI info. Now Flask."
  Act:   search_web("Flask Python framework")
  Observe: [search results]
  ... (5 frameworks)
  Think: "I have all info. Let me compile the comparison."
  Act:   generate_comparison(all_data)
  Observe: [comparison table]
  Think: "Complete. Return to user."
  Return: "Here's the comparison of the top 5 Python frameworks..."
```

---

## The ReAct Pattern (Reasoning + Acting)

ReAct is the foundational agent architecture:

```
Thought: [reasoning about what to do]
Action: [tool to call] + [arguments]
Observation: [tool result]
Thought: [reasoning based on result]
... repeat until done
Thought: I have enough information to answer.
Final Answer: [answer to user]
```

```python
from anthropic import Anthropic
import json
import requests

client = Anthropic()

# Define the agent's tools
TOOLS = [
    {
        "name": "web_search",
        "description": "Search the web for current information on any topic",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"}
            },
            "required": ["query"]
        }
    },
    {
        "name": "read_url",
        "description": "Read the content of a URL",
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "URL to read"}
            },
            "required": ["url"]
        }
    },
    {
        "name": "write_file",
        "description": "Write content to a file",
        "input_schema": {
            "type": "object",
            "properties": {
                "filename": {"type": "string"},
                "content": {"type": "string"}
            },
            "required": ["filename", "content"]
        }
    },
    {
        "name": "run_python",
        "description": "Execute Python code and return the output",
        "input_schema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python code to run"}
            },
            "required": ["code"]
        }
    }
]

# Tool implementations
def web_search(query):
    """Mock web search — replace with real API (SerpAPI, Tavily, etc.)"""
    return f"Search results for '{query}': [result1, result2, result3]"

def read_url(url):
    """Read URL content."""
    try:
        response = requests.get(url, timeout=10)
        return response.text[:3000]  # first 3000 chars
    except Exception as e:
        return f"Error reading {url}: {e}"

def write_file(filename, content):
    with open(filename, 'w') as f:
        f.write(content)
    return f"Written to {filename} ({len(content)} chars)"

def run_python(code):
    """Execute Python code safely."""
    import io, contextlib
    output = io.StringIO()
    try:
        with contextlib.redirect_stdout(output):
            exec(code, {})
        return output.getvalue()
    except Exception as e:
        return f"Error: {e}"

def execute_tool(name, inputs):
    if name == "web_search": return web_search(**inputs)
    if name == "read_url":   return read_url(**inputs)
    if name == "write_file": return write_file(**inputs)
    if name == "run_python": return run_python(**inputs)
    return f"Unknown tool: {name}"


class Agent:
    def __init__(self, system_prompt="You are a helpful agent."):
        self.system_prompt = system_prompt
        self.messages = []
        self.max_iterations = 10

    def run(self, user_input):
        self.messages = [{"role": "user", "content": user_input}]
        iteration = 0

        print(f"User: {user_input}\n")

        while iteration < self.max_iterations:
            iteration += 1

            response = client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=4096,
                system=self.system_prompt,
                tools=TOOLS,
                messages=self.messages
            )

            # Add assistant response to history
            self.messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "end_turn":
                # Agent is done
                final_text = next(
                    (block.text for block in response.content if hasattr(block, 'text')),
                    ""
                )
                print(f"Final Answer: {final_text}")
                return final_text

            if response.stop_reason == "tool_use":
                tool_results = []
                for block in response.content:
                    if block.type == "tool_use":
                        print(f"[Tool: {block.name}({json.dumps(block.input)[:80]}...)]")
                        result = execute_tool(block.name, block.input)
                        print(f"[Result: {str(result)[:100]}...]\n")
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": str(result)
                        })

                self.messages.append({"role": "user", "content": tool_results})

        return "Max iterations reached."


# Use it
agent = Agent(system_prompt="""You are a research agent. When given a task:
1. Break it into steps
2. Use tools to gather information
3. Compile a comprehensive answer
Be thorough but efficient.""")

result = agent.run("What are the key differences between PyTorch and TensorFlow in 2025?")
```

---

## The Economics of Agent Loops: Deriving the Cost Curve

The `Agent.run()` loop above looks innocent — it's a `while` loop that calls the API and
appends messages. But look closely at line 170: `messages=self.messages`. Every single
API call resends the **entire** conversation history so far, because the Messages API is
stateless — the server has no memory of previous calls. This one fact drives the entire
cost structure of production agents, and it is worth deriving precisely rather than
hand-waving "context grows, so cost grows."

### Derivation: why a naive N-turn loop costs O(N²) tokens, not O(N)

Define:
- `H_0` = the fixed prefix sent on every call: system prompt + tool schemas + the original
  user query (this never shrinks).
- `c` = the average number of *new* tokens added to history per completed turn (the
  assistant's thought/tool-call text plus the tool's observation that gets appended).
- `H_i` = total history size after turn `i` completes: `H_i = H_0 + i·c`.
- `N` = total number of turns until the agent emits a final answer.

The **input** (prompt) tokens billed on turn `i` are the *entire* history built up through
the end of turn `i-1`, i.e. `H_{i-1}`, because that's what gets resent as the prompt for
turn `i`. So the total prompt tokens billed across the whole session is:

```
Total_input = Σ (i=1 to N) H_{i-1}
            = Σ (i=1 to N) [H_0 + (i-1)·c]
            = N·H_0 + c · Σ (i=1 to N) (i-1)
            = N·H_0 + c · [0 + 1 + 2 + ... + (N-1)]
            = N·H_0 + c · N(N-1)/2
```

using the standard identity `Σ(k=0 to N-1) k = N(N-1)/2`. Expand the quadratic term:

```
Total_input = N·H_0 + (c/2)·N² − (c/2)·N
```

For large `N`, the `N²` term dominates both the `N·H_0` term and the `(c/2)·N` term, so:

```
Total_input = Θ(N²)   as N → ∞
```

This is the key insight: **each turn only adds a constant `c` tokens of genuinely new
content, yet the total token bill grows quadratically in the number of turns**, because
every one of those constant-size additions gets re-billed on every subsequent turn. A
20-turn agent doesn't cost roughly 4x a 5-turn agent (linear) — it costs roughly 16x
(quadratic), holding `c` and `H_0` fixed. This is precisely analogous to the classic
"printing a growing array N times" analysis in algorithms: N operations each touching an
O(N)-sized structure is O(N²) total work, even though each operation individually looks
cheap.

### Derivation: expected tool calls under per-step failure probability

A second cost driver is unreliable tools. Suppose a single tool call succeeds
independently with probability `p` on each attempt, and the agent retries the *same* step
until it succeeds (rather than aborting). The number of attempts `X` until the first
success follows a geometric distribution: `P(X = n) = p·(1-p)^(n-1)`. Its expectation is
derived from first principles:

```
E[X] = Σ (n=1 to ∞) n · p · (1-p)^(n-1)
```

Let `q = 1-p`. Use the standard power-series trick: since `Σ(n=1 to ∞) n·q^(n-1) = 1/(1-q)²`
(the derivative of the geometric series `Σ q^n = 1/(1-q)`), substitute:

```
E[X] = p · Σ (n=1 to ∞) n·q^(n-1) = p · 1/(1-q)² = p · 1/p² = 1/p
```

So the expected number of attempts for one step is `1/p`. If a task requires `k`
*independent, sequential* steps, each retried locally until success, linearity of
expectation gives:

```
E[total tool calls] = k / p
```

For `p = 0.9` and `k = 10`: `E = 10/0.9 ≈ 11.1` calls — barely more than the ideal 10.
For `p = 0.5` and `k = 10`: `E = 10/0.5 = 20` calls — double the ideal, doubling both cost
and wall-clock latency. This is why a tool's reliability isn't just a UX nicety — it's a
direct multiplier on your agent's token bill.

### Worked Example 1 — a 5-step agent loop, hand-computed

Set up realistic numbers for a Claude Sonnet-class model priced at **$3 / MTok input,
$15 / MTok output** (MTok = million tokens):

- `H_0` (system prompt 500 + tool schemas 300 + user query 100) = **900 tokens**
- Each turn: assistant thought + tool call ≈ 150 output tokens, tool observation ≈ 250
  tokens appended to history → `c = 400 tokens/turn`
- `N = 5` turns, then a final answer on turn 5 (kept at the same 150 output tokens for
  simplicity)

| Turn | Input tokens (= H_{i-1}) | Output tokens | History after turn (H_i) |
|---|---|---|---|
| 1 | 900 | 150 | 1,300 |
| 2 | 1,300 | 150 | 1,700 |
| 3 | 1,700 | 150 | 2,100 |
| 4 | 2,100 | 150 | 2,500 |
| 5 | 2,500 | 150 | 2,900 |

Total input tokens = 900 + 1,300 + 1,700 + 2,100 + 2,500 = **8,500 tokens**
Total output tokens = 5 × 150 = **750 tokens**

Cost:
```
input_cost  = 8,500 / 1,000,000 × $3  = $0.0255
output_cost =   750 / 1,000,000 × $15 = $0.01125
TOTAL       = $0.03675
```

Now the "wasted resend" calculation: the amount of genuinely *unique* content ever
produced is `H_5 = 2,900 tokens` (the final history size). But we paid to transmit
**8,500 input tokens** across the 5 calls. The wasted fraction — tokens billed purely
because old content got resent — is:

```
wasted = (8,500 − 2,900) / 8,500 = 5,600 / 8,500 ≈ 0.659 → 65.9% wasted
```

Nearly two-thirds of every dollar spent on input tokens in this 5-turn loop paid for
re-transmitting content the model had already seen and paid for once before. That
fraction only gets worse as `N` grows, per the O(N²) derivation above.

### Worked Example 2 — an 18-turn loop with retries, parallel tool calls, and prompt caching

Now a harder, more realistic case: an agent that (a) makes 6 ordinary sequential tool
calls, (b) fires 3 tools **in parallel** in a single turn, (c) hits a flaky tool and
retries it twice before succeeding, then (d) continues for 7 more ordinary turns and
emits a final answer. Same pricing ($3/$15 per MTok), `H_0 = 900`.

| Turns | Description | Increment added per turn (`c_i`) |
|---|---|---|
| 1–6 | ordinary tool calls | 400 each (150 out + 250 observation) |
| 7 | 3 parallel tool calls in ONE model call | 200 out (3 tool_use blocks) + 750 obs (3×250) = 950 |
| 8–9 | same tool retried twice, fails both times | 250 each (150 out + 100-token error) |
| 10 | retry succeeds | 400 |
| 11–17 | ordinary tool calls | 400 each |
| 18 | final answer, no further tool call | 300 out, 0 observation |

Running history `H_i` (cumulative): 900 → 1,300 → 1,700 → 2,100 → 2,500 → 2,900 → 3,300 →
4,250 → 4,500 → 4,750 → 5,150 → 5,550 → 5,950 → 6,350 → 6,750 → 7,150 → 7,550 → 7,950.

**Without caching:** summing `H_{i-1}` for all 18 turns gives total input tokens =
**80,600**, and total output tokens = 6×150 + 200 + 150×3 + 7×150 + 300 = **2,900**.

```
input_cost  = 80,600 / 1e6 × $3  = $0.2418
output_cost =  2,900 / 1e6 × $15 = $0.0435
TOTAL (no caching) = $0.2853
```

**With prompt caching:** Anthropic's cache pricing charges a **write** at 1.25× the base
input rate the first time a block of tokens is seen, and a **read** at 0.1× the base rate
every time that cached block is reused unchanged. In this loop, each turn's input splits
into "history already seen last turn" (a cache read) and "the increment added since last
turn" (a cache write). Turn 1 is 100% write (nothing cached yet); turns 2–18 each read the
previous turn's full history and write only that turn's new increment. Summing:

```
total cache-read tokens  = H_0 + H_1 + ... + H_16 = 72,650 tokens
total cache-write tokens = c_0 + c_1 + ... + c_17  = H_17 = 7,950 tokens   (all unique content, written exactly once)

read_cost  = 72,650 / 1e6 × (0.1 × $3)  = 72,650 / 1e6 × $0.3  = $0.021795
write_cost =  7,950 / 1e6 × (1.25 × $3) =  7,950 / 1e6 × $3.75 = $0.0298125
input_cost (cached) = $0.021795 + $0.0298125 ≈ $0.0516
output_cost (unchanged — caching never applies to generated tokens) = $0.0435
TOTAL (with caching) ≈ $0.0951
```

**Comparison:** $0.2853 → $0.0951 is a **~3.0x cost reduction** on this exact 18-turn
session (the write charge still dominates early because the history is short-lived
relative to how often each chunk gets reread; in longer sessions where old content is
reread dozens more times before the task ends, the discount factor climbs toward the
theoretical ~10x ceiling implied by the 0.1x read rate). Two more things this example
makes concrete: the retry loop (turns 8–9) directly matches the geometric-distribution
derivation above — 2 failures then a success is one realized draw from a geometric
distribution, and with an observed 3 attempts for that step, an implied `p ≈ 1/3 ≈ 0.33`
for that particular flaky tool; and the parallel-call turn (turn 7) shows that "3 tool
calls" only costs **one** model call's worth of quadratic-history resending, not three —
parallelizing independent tool calls within a turn is a strict cost win over doing them
as 3 separate sequential turns (which would have added 2 extra rounds of full-history
resend).

---

## Memory Systems for Agents

### Short-term Memory — The Conversation Window

```python
class ConversationMemory:
    def __init__(self, max_messages=20):
        self.messages = []
        self.max_messages = max_messages

    def add(self, role, content):
        self.messages.append({"role": role, "content": content})
        # Sliding window: drop oldest messages to stay within context limit
        if len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages:]

    def get_messages(self):
        return self.messages
```

### Long-term Memory — Vector Store

```python
from sentence_transformers import SentenceTransformer
import chromadb
import json

class LongTermMemory:
    def __init__(self):
        self.embed_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.client = chromadb.PersistentClient("./agent_memory")
        self.collection = self.client.get_or_create_collection("memories")

    def store(self, content, metadata=None):
        """Store a memory."""
        memory_id = str(len(self.collection.get()['ids']))
        embedding = self.embed_model.encode(content).tolist()
        self.collection.add(
            ids=[memory_id],
            embeddings=[embedding],
            documents=[content],
            metadatas=[metadata or {}]
        )

    def recall(self, query, k=5):
        """Retrieve relevant memories."""
        query_embedding = self.embed_model.encode(query).tolist()
        results = self.collection.query(query_embeddings=[query_embedding], n_results=k)
        return results['documents'][0]

# In the agent:
memory = LongTermMemory()

# After each important interaction:
memory.store(
    f"User asked about PyTorch vs TensorFlow. Key facts: [summary]",
    metadata={"topic": "ml_frameworks", "date": "2025-05-29"}
)

# At start of each new session, recall relevant memories:
relevant_memories = memory.recall("machine learning frameworks")
context = "\n".join(relevant_memories)
system_prompt = f"Relevant past context:\n{context}\n\nYou are a helpful agent..."
```

---

## Planning — Breaking Complex Tasks Down

```python
PLANNING_PROMPT = """You are a planning agent. Given a complex task, break it into
a sequential list of steps where each step is either:
1. A tool call (specify tool name and inputs)
2. A reasoning step (specify what to think about)

Return a JSON array of steps. Each step:
{
  "type": "tool" or "reason",
  "description": "what this step does",
  "tool": "tool_name" (if type=tool),
  "inputs": {...} (if type=tool)
}
"""

def create_plan(task):
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        system=PLANNING_PROMPT,
        messages=[{"role": "user", "content": f"Task: {task}"}]
    )
    return json.loads(response.content[0].text)

# Create plan, then execute step by step
plan = create_plan("Analyze CSV file, find top 10 customers by revenue, create a chart")
for step in plan:
    print(f"Executing: {step['description']}")
    if step['type'] == 'tool':
        result = execute_tool(step['tool'], step['inputs'])
```

---

## When Agents Work vs When They Fail

```
AGENTS WORK WELL FOR:
  ✅ Multi-step research tasks with clear goals
  ✅ Data analysis pipelines (load → clean → analyze → report)
  ✅ Code generation + testing loops
  ✅ Well-defined tasks with verifiable outcomes

AGENTS FAIL ON:
  ❌ Ambiguous goals ("make it better")
  ❌ Very long tasks (context window fills up with history)
  ❌ Tasks requiring judgment about real-world consequences
  ❌ When tools are unreliable (agent gets confused by errors)
  ❌ Tasks requiring consistent state across many steps

KEY INSIGHT:
  Agents are not magic. They're LLMs that can use tools in a loop.
  They fail at everything LLMs fail at, plus they accumulate errors over many steps.
  Keep agent tasks focused and include verification steps.
```

---

## Failure Modes & Production War Stories

### War Story 1 — the infinite same-tool loop

A coding agent was given "make the tests pass." It called `run_tests`, saw a
`ModuleNotFoundError: No module named 'requests'`, and — instead of running `pip install
requests` — called `run_tests` again with no changes. And again. Over a 40-minute
session it called `run_tests` **47 times out of 52 total tool calls (90.4%)**. Each call
resent the growing history (averaging ~3,300 input tokens by the end), so the wasted
calls alone cost `47 × 3,300 / 1e6 × $3 ≈ $0.47` — small in isolation, but this pattern
ran across ~600 sessions/day before anyone noticed, costing roughly $280/day for zero
useful work. **Diagnosis:** a log query counting `(tool_name)` frequency per session
flagged any session where one tool exceeded 50% of total calls. **Root cause:** the
model's plan wasn't being invalidated by repeated identical failures — nothing in the
loop told it "you already tried this exact thing and got the exact same error." **Fix:**
added a repeated-call detector — hash `(tool_name, canonicalized_args)` and track the last
5 calls; if the same hash appears 3+ times with an unchanged observation, inject a forced
system message ("You have called this exact tool with these exact arguments 3 times and
gotten the same error each time. Try a fundamentally different approach.") before letting
the loop continue.

### War Story 2 — a 214-turn runaway before the timeout caught it

An autonomous file-organizing agent oscillated between `list_files` and `read_file`
for **214 turns** because a stale cached directory listing kept referencing a file that
had already been moved, so `read_file` failed, and the agent re-listed the directory,
got the same stale cache entry, and tried again. `max_iterations` was set to 500 (too
generous), so nothing stopped it until a separate wall-clock timeout fired at 214 turns.
Cost: average 6,200 input tokens/turn × 214 turns = 1,326,800 input tokens (`$3.98`) plus
~214 × 180 output tokens = 38,520 tokens (`$0.58`), **≈$4.56 for one session that produced
nothing**. At 400 similar sessions/day (a real observed rate after a caching layer bug
shipped), that's **$1,824/day** in pure waste. **Diagnosis:** a cost-per-session
dashboard flagged any session above a $1.00 outlier threshold — this session was 4.5x
the threshold. **Fix:** two independent controls, not one — `max_iterations` dropped to
25 (matched to the 95th-percentile legitimate session length of ~18 turns) AND a hard
per-session cost cap of $0.50 enforced server-side, killing the loop regardless of what
the model itself believes about whether it's "almost done."

### War Story 3 — tool schema ambiguity causing systematic misfires

Two tools, `search_customers(query)` and `search_orders(query)`, were both described as
"search for records matching query." On a 40-case eval set requiring order lookups, the
model called `search_customers` instead of `search_orders` in **23 of 40 cases (57.5%
misfire rate)** — worse than a coin flip toward the wrong tool. **Diagnosis:** logging
`(query, tool_called, tool_that_should_have_been_called)` and building a 2x2 confusion
matrix showed the errors weren't random — they clustered on queries containing both a
customer name and an order concept ("orders from Jane Smith"), where the customer name
token dominated the model's tool choice. **Fix:** rewrote both descriptions to be
mutually exclusive with an explicit disambiguation rule ("use search_orders for anything
about purchases, shipments, or order status, even if a customer name is present; use
search_customers only for account/profile lookups") and added one example query to each
schema's description. Re-running the same 40-case eval dropped the misfire rate to **3/40
(7.5%)** — a 7.7x improvement from a schema-text change alone, no model or code change.

### War Story 4 — context overflow and "lost in the middle"

A 60-turn document-QA agent added ~800 tokens/turn to history, reaching 48,000 tokens by
turn 60 — well inside a 200K-token context window, so nothing errored. Yet accuracy on
probe questions like "what did the tool call at turn 12 return?" dropped from **92%
correct for facts introduced in turns 1–20** to **61% correct for facts introduced in
turns 40–60** even though the *later* facts were, if anything, more recent and should
have been easier to recall. **Diagnosis:** injecting a probe question every 10 turns that
referenced a specific fact from a known earlier turn, then bucketing recall accuracy by
"position in context," revealed the classic lost-in-the-middle curve — high accuracy for
the most recent ~10 turns and the very first turn (system prompt), a trough in the
middle. **Root cause:** attention over long contexts isn't uniform; content stashed in
the middle of a large prompt gets systematically under-weighted relative to content at
the start or end, independent of whether it technically "fits." **Fix:** rolling
summarization — every 10 turns, compress the oldest 10 turns into a ~200-token
structured summary and splice it in place of the raw messages, capping effective history
growth from 800 tokens/turn to roughly 20 tokens/turn amortized over a long session.
Recall accuracy on the same probes recovered to **88%**.

### War Story 5 — a race condition from parallel tool calls on shared state

An inventory agent issued 4 parallel tool calls in a single turn:
`update_inventory(sku=X, delta=-3)` four times for the same SKU (a bulk order split
across 4 line items), each implemented as a read-then-write (`qty = get(sku); set(sku,
qty - 3)`) over separate DB connections. Two of the four decrements were lost to a
classic read-modify-write race, leaving inventory off by **6 units** (expected total
delta -12, observed delta -6) in roughly **1 out of 150 parallel-batch turns (~0.7%)** —
rare, but each incident silently corrupted real inventory data with no error thrown.
**Diagnosis:** a nightly reconciliation job comparing the sum of all `delta` arguments
issued in a batch against the actual before/after change in the database caught the
mismatch. **Fix:** replaced the read-modify-write pattern with a single atomic SQL
statement (`UPDATE inventory SET qty = qty - 3 WHERE sku = X`), and added a standing rule
in the agent's tool-orchestration layer: **never allow two tool calls within the same
parallel batch to write the same row or resource** — such calls get serialized
automatically before execution rather than dispatched concurrently.

---

## Summary

- Agents = LLMs in a loop with tools, stopping when the task is done
- ReAct: Think → Act → Observe → Think → ... → Final Answer
- Because the Messages API is stateless, resending full history every turn makes a naive
  N-turn loop's token cost grow as O(N²), not O(N) — derived above, and prompt caching
  cuts the constant factor (~3x–10x observed) without changing the underlying quadratic
  shape; only bounding history size (summarization) makes it O(N)
- Short-term memory: conversation history (sliding window for long sessions)
- Long-term memory: vector store of important past interactions (RAG on agent history)
- Planning: create a step-by-step plan first, then execute
- Keep agent tasks focused; add max_iterations AND a hard cost cap as safety nets — a
  single runaway session can cost dollars, and multiplies fast across concurrent sessions

---

## Check Your Understanding — Q&A

### Q1. Why do agents need a max_iterations limit?

**Answer:** Without a limit, a poorly-designed tool, ambiguous task, or model confusion can
cause the agent to loop indefinitely — calling tools, getting results that don't satisfy
the goal, calling tools again. This wastes tokens ($$) and never returns. max_iterations
is a safety circuit breaker. In production, also add time limits and cost limits. When
max_iterations is hit, the agent should return its partial result and explain what it
was unable to complete, rather than silently failing.

---

### Q2. An agent has access to a file system tool. After completing task A, it starts task B but the earlier files interfere. How do you fix this?

**Answer:** Use a per-session workspace directory. Each agent session gets its own isolated
directory (e.g., `/tmp/agent_session_{uuid}/`). Tools operate within that directory only.
After the session completes, the directory is cleaned up. This prevents state leakage
between tasks. More broadly: design tool implementations to be stateless where possible
and make state explicit (pass filenames as inputs, not rely on implicit state).

---

### Q3. Your agent performs a web search but then makes up facts that weren't in the search results. What's happening?

**Answer:** The model is mixing retrieved information with its parametric memory (hallucination).
The model saw some relevant search results but then "filled in" details from its training data.
Fix: Add to system prompt "Use ONLY information from tool results. If not in results, say so."
Also: improve search result formatting to make clear what is cited vs what is the model's
reasoning. Consider adding a citation step where the model must reference which tool result
each claim comes from.

---

### Q4. What's the difference between a tool and a function call in the context of LLM agents?

**Answer:** They're functionally the same thing. The model generates a structured JSON request
specifying which function/tool to call and with what arguments. Your code executes the actual
function. "Tool use" is Anthropic's terminology; "function calling" is OpenAI's. Both use
the same pattern: define schema → model outputs structured call → you execute → return result.
The model never executes code directly — it generates the specification, your application
implements and runs the actual logic, and returns the result as context for the next step.

---

## Interview-Level Drills

### D1. Derive why a naive N-turn agent loop's token cost grows as O(N²), even though each turn only adds a constant amount of new content.

**Answer:** Let `H_0` be the fixed prefix (system prompt + tool schemas + initial query)
and `c` be the average tokens added to history per completed turn. History after turn `i`
is `H_i = H_0 + i·c`. Because the API is stateless, the input tokens billed on turn `i`
equal the *entire* prior history, `H_{i-1}`. Total input tokens across `N` turns is
`Σ(i=1 to N) H_{i-1} = Σ(i=1 to N) [H_0 + (i-1)c] = N·H_0 + c·Σ(i=1 to N)(i-1) = N·H_0 +
c·N(N-1)/2`. Expanding, `Total = N·H_0 + (c/2)N² − (c/2)N`. As `N` grows, the `N²` term
dominates the linear terms, so `Total = Θ(N²)`. The intuitive reason: each of the `N`
calls is billed for an amount of content that itself grows linearly with how far into
the session you are, so it's "N things, each O(N) sized" — the same shape as summing an
arithmetic series, which is always quadratic. Concretely, in the 5-turn worked example in
this lesson, only 2,900 tokens of content were ever *produced*, but 8,500 input tokens
were *billed* — a 2.9x inflation factor that would grow further with more turns.

---

### D2. Derive the expected number of tool calls to complete a task made of k independent sequential steps, each of which succeeds with probability p on any given attempt (retried locally until success). What does this imply about chaining unreliable tools?

**Answer:** For one step, the number of attempts until success is geometrically
distributed: `P(X=n) = p(1-p)^(n-1)`, with expectation derived via the power-series
identity `Σ(n=1 to ∞) n·q^(n-1) = 1/(1-q)²` for `q=1-p`: `E[X] = p·Σn·q^(n-1) = p/(1-q)² =
p/p² = 1/p`. By linearity of expectation over `k` independent steps, `E[total calls] =
k/p`. For `p=0.9, k=10`: `E=11.1` — a modest 11% overhead. For `p=0.5, k=10`: `E=20` — a
full 2x overhead in cost and latency. The implication for chaining tools: reliability
multiplies, not adds, into cost. Two tools at `p=0.9` chained give an effective step
success rate that still costs `k/p` per tool locally-retried, but if failures require
restarting the *entire chain from scratch* rather than retrying in place, the expected
number of full restarts becomes `1/p^k`, which for `p=0.9, k=10` is `1/0.9^10 ≈ 2.87` — far
worse than the 1.11x overhead of local retries. This is the quantitative argument for
building checkpointed, step-level retry rather than task-level retry into agent
orchestration.

---

### D3. Why do agents get stuck in infinite tool-call loops, and how would you detect this programmatically in production?

**Answer:** The mechanism is that the agent's next action is re-derived from the message
history at every turn, and if a tool's error message doesn't clearly signal "this
approach is fundamentally wrong" (as opposed to "try again"), the model has no strong
gradient pushing it away from repeating the same plausible-looking action — especially
when the action is the "obviously correct" one from a shallow reading of the task (e.g.,
"tests are failing" → "run the tests again"). Detection: maintain a rolling window of the
last 5 or so `(tool_name, canonicalized_args)` tuples per session; if any tuple appears 3+
times in that window with materially unchanged observations, flag a loop. A stricter
variant also catches alternating cycles (A, B, A, B, ...) by checking for short periodic
repeats, not just exact repeats. Once flagged, don't silently kill the session — inject
an explicit corrective message naming the repeated action and forcing a different
strategy, and only escalate to a hard abort if the loop persists after that
intervention. In the war story in this lesson, a detector firing at repeat #3 (rather than
waiting for the 47th identical call or the `max_iterations` hard cap) would have saved
roughly 90% of the wasted iterations in that session.

---

### D4. What breaks when you scale an agent system from 1 to 1,000 concurrent sessions? Give at least three distinct failure surfaces with numbers.

**Answer:** (1) **Rate limits:** if each active session issues roughly one API call every
3 seconds during its loop, 1,000 concurrent sessions produce `1000/3 ≈ 333 requests/sec =
20,000 requests/min` — 20x over a typical 1,000 req/min provider tier, causing cascading
429 errors unless you add a request queue with backpressure and per-session pacing. (2)
**Cost concentration from outliers:** if even 1% of sessions degrade into a 200+ turn
runaway loop costing ~$4.50 each (as in the war story above), 1,000 sessions/day produces
~10 runaway sessions/day = $45/day in pure waste that scales linearly with volume and is
invisible in an average-cost metric — you need per-session cost caps, not just an
aggregate budget alarm. (3) **Shared mutable state:** a tool implementation that reads
then writes a shared resource (a DB row, an in-memory cache, a file) is invisible-safe at
1 session but produces race conditions at scale — the inventory war story showed a ~0.7%
corruption rate on parallel writes to the same row, which at 1,000 sessions/day times an
average of a few parallel-write batches per session translates into dozens of
silent data-corruption incidents per day if not fixed with atomic operations and
write-serialization on shared keys.

---

### D5. An agent's cost per task spiked 10x overnight with no code changes. What's the first thing you check, and what are the top 3 likely root causes?

**Answer:** First check: turns-per-session and input-tokens-per-turn, broken out from the
aggregate $/day number — because a 10x cost spike from an O(N²) cost structure almost
always maps to a change in *behavior* (more turns, or bigger context per turn), not a
pricing change, and this is the cheapest single dashboard query to distinguish the two.
Ranked root causes: **(1) most likely — an upstream tool started failing or timing out**,
inflating average turns-per-session from, say, 6 to 60 (directly explaining a 10x jump
given the quadratic cost curve, since cost scales roughly with `N²`); **(2) a prompt or
tool-schema change introduced ambiguity** between two tools, causing the model to
oscillate trying to disambiguate, which similarly inflates turn count without any pricing
or traffic change; **(3) a shift in input data size** — e.g., users started attaching
50-page documents instead of 5-page ones, inflating `H_0` and therefore every turn's
resent history by roughly 10x even at a *normal* turn count. Because (1) and (2) show up
as elevated turn counts and (3) shows up as elevated `H_0` with normal turn counts, the
turns-per-session metric alone usually localizes which bucket you're in within minutes.

---

### D6. Does prompt caching change the O(N²) cost curve of an agent loop to O(N), or does it stay O(N²)? Prove your answer.

**Answer:** It stays O(N²) in raw token-throughput terms, but with a much smaller
constant. With caching, each turn's input splits into a cache *read* (previously seen
history, priced at ~0.1x base rate) and a cache *write* (the increment new since last
turn, priced at ~1.25x base rate). The read volume across the session is still `Σ(i=1 to
N) H_{i-2}` — the same quadratic sum as the uncached case, just billed at a 0.1x
multiplier instead of 1x. So cost becomes approximately `0.1·r·(c/2)N² + 1.25·r·H_N`
instead of `r·(c/2)N²` — the dominant quadratic term shrinks by roughly 10x, but the shape
is unchanged; doubling `N` still roughly quadruples the (now smaller) cost, it doesn't
just double it. The 18-turn worked example in this lesson confirms this numerically: cost
dropped from $0.2853 to $0.0951 (≈3x, not yet the full 10x ceiling because the session is
short enough that write charges — which aren't discounted — still make up a large share).
The only way to actually get to O(N) is to bound `H_i` itself with a constant cap, e.g.
via the rolling-summarization fix in War Story 4, which caps effective per-turn growth
instead of just discounting the price of resending an ever-growing history.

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
