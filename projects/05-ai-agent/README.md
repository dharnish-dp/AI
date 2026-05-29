# Project 05 — AI Research Agent

## What You Build
A ReAct agent that can research topics, execute code, read files, and write reports.
Given a task, it autonomously plans and executes multi-step workflows.

## Skills Applied
Lessons 25 (LLM APIs), 26 (agents), 27 (vector databases), 22 (prompting)

## The Task
Build an agent that can:
- Search and summarize information from web/files
- Execute Python code to analyze data
- Write results to files
- Answer complex multi-step research questions

## What You Build Step by Step

### Step 1: Tool Definitions
- `web_search(query)` — search the web (Tavily or SerpAPI)
- `read_file(path)` — read text/CSV files
- `run_python(code)` — execute Python safely
- `write_file(filename, content)` — save results
- `semantic_search(query)` — search document collection

### Step 2: Agent Loop
- ReAct pattern: Think → Act → Observe → Think → ...
- Multi-turn conversation with tool results
- Max iterations safety limit
- Thought chain logging for debugging

### Step 3: Memory
- Short-term: conversation history (sliding window)
- Long-term: ChromaDB storage of important facts/results
- Session summaries compressed at context limit

### Step 4: Task Examples to Test
1. "Research the latest Python web frameworks and compare FastAPI vs Django"
2. "Analyze the CSV file, find top revenue customers, create a summary report"
3. "Search for papers about RAG, summarize the 3 most cited ones"

### Step 5: Web Interface
- Streamlit chat UI
- Show agent's thought process (expandable)
- Display tool call logs
- Save conversation history

## Expected Results
- Successfully completes 4+ step research tasks
- Handles tool errors gracefully
- Produces well-structured markdown reports

## Setup

```bash
pip install anthropic chromadb sentence-transformers streamlit
pip install tavily-python  # for web search
# Sign up for Tavily API key (free tier: 1000 searches/month)
```

## Files to Create
- `tools.py` — all tool implementations
- `agent.py` — agent loop and memory
- `app.py` — Streamlit interface
- `test_agent.py` — test cases for each tool type
