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

## Summary

- Agents = LLMs in a loop with tools, stopping when the task is done
- ReAct: Think → Act → Observe → Think → ... → Final Answer
- Short-term memory: conversation history (sliding window for long sessions)
- Long-term memory: vector store of important past interactions (RAG on agent history)
- Planning: create a step-by-step plan first, then execute
- Keep agent tasks focused; add max_iterations as a safety net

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
