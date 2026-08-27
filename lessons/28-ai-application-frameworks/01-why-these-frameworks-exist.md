# 28.1 — Why These Frameworks Exist

**One-sentence idea:** frameworks like LangChain and LlamaIndex exist because the same handful of wiring patterns — call the model, retrieve context, call a tool, loop — get rebuilt by hand in every project, so someone packaged the wiring once.

**Builds on:** [27.3 — The Agent Loop](../27-ai-agents/03-the-agent-loop.md)

## The picture

```
   WITHOUT A FRAMEWORK                       WITH A FRAMEWORK

   your code:                                your code:
   ┌───────────────────────┐                 ┌───────────────────────┐
   │ format the prompt     │                 │ PromptTemplate(...)   │
   │ call the LLM API      │                 │ ChatModel(...)        │
   │ parse the JSON reply  │                 │ OutputParser(...)     │
   │ embed the query       │                 │ Retriever(...)        │
   │ search the vector DB  │  ← every team    │                       │  ← same pieces,
   │ stitch context in     │    writes this   │ prompt | model        │    already written,
   │ re-call the LLM       │    by hand,      │        | retriever    │    already tested
   │ parse the tool call   │    slightly      │        | parser       │    against many
   │ run the tool          │    differently   │                       │    LLMs / vector DBs
   │ loop back             │                  │                       │
   └───────────────────────┘                 └───────────────────────┘
```

## The everyday version

- Think of building furniture. You *could* mill your own lumber, cut your own screws, forge your own hinges — every time, for every bookshelf.
- Or you could buy standard screws, hinges, and pre-cut boards, and just assemble them. The bookshelf still needs *your* design decisions (how tall, how many shelves) — but you're not reinventing the screw.
- Modules 22–27 taught you how to mill the lumber yourself: raw API calls ([22.1](../22-llm-apis/01-what-actually-happens-when-you-call-an-llm-api.md)), retrieval ([23.1](../23-vector-databases/01-why-searching-by-meaning-needs-vectors.md), [25](../25-rag/02-retrieve-then-generate.md)), prompts ([24.1](../24-prompt-engineering/01-what-a-prompt-actually-controls.md)), tool calling and the agent loop ([27.2](../27-ai-agents/02-tools-and-function-calling.md), [27.3](../27-ai-agents/03-the-agent-loop.md)).
- A framework is the box of standard screws and hinges for those exact pieces — a `PromptTemplate` instead of hand-formatted f-strings, a `Retriever` instead of a hand-written vector search call, an `AgentExecutor` instead of a hand-written while-loop.

## What a framework actually gives you

- **Pre-built pieces** for patterns you'd otherwise write yourself: prompt templates, output parsers, retrievers, memory objects, agent loops.
- **Swappable backends** — the same `Retriever` interface works whether the vector store underneath is Chroma, Pinecone, or something else; the same chat interface works across many model providers.
- **Shared vocabulary** — "chain," "retriever," "tool," "agent" mean roughly the same thing across a team and across tutorials, instead of everyone naming their own wiring differently.
- **None of this is new capability.** Every framework operation is something you could write yourself with the raw API from [Module 22](../22-llm-apis/) — the framework just saves you from writing the same twenty lines again.

## From words to the decision

| Situation | What the framework buys you |
|---|---|
| One-off script, one LLM call | Nothing — raw API call is shorter and clearer |
| RAG pipeline reused across many documents/queries | Pre-built retrieval + prompting pieces, so you assemble instead of reinvent |
| Team already fighting with hand-rolled agent loops | A tested, pre-built loop instead of a custom one with the same bugs everyone else already hit |
| Need to swap vector DBs or model providers later | A shared interface, so swapping means changing one line, not rewriting the pipeline |

The next two lessons cover the two main *shapes* these pre-built pieces get assembled into — chains and agents — and how to tell them apart.

**Check yourself:** A framework's `Retriever` object and a hand-written function that embeds a query and searches a vector database do the same job. What, specifically, does the framework version add on top of "does the same job"?

**Next:** [28.2 — Chains vs. Agents](02-chains-vs-agents.md)
