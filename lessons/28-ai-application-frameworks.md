# Lesson 28 — AI Application Frameworks: LangChain & LlamaIndex

## Goal
Understand LangChain and LlamaIndex — the two dominant frameworks for building
AI applications. Know when to use them and when to build from scratch.

## Prerequisites
Lesson 27 — AI Agents, Lesson 23 — Vector Databases

## After This Lesson You Will Be Able To
- Build production RAG applications with LlamaIndex
- Create chains and agents with LangChain
- Evaluate when to use a framework vs custom code
- Use LangSmith for debugging and monitoring

---

## Framework vs Raw API — When to Use Which

```
USE A FRAMEWORK WHEN:
  - You need standard pipelines (RAG, agents) quickly
  - Team already knows the framework
  - Benefit from community integrations (80+ vector DBs, 100+ LLMs)
  - Need built-in tracing/monitoring

BUILD FROM SCRATCH WHEN:
  - Framework abstractions don't fit your use case
  - You need maximum control over prompts and logic
  - Debugging framework issues costs more than building custom
  - Performance is critical (frameworks add latency overhead)
  - You're learning (frameworks hide what's happening)
```

---

## LlamaIndex — Best for RAG and Data Indexing

LlamaIndex specializes in connecting LLMs to your data.

### Complete RAG in 20 Lines

```python
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.llms.anthropic import Anthropic
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# Configure models
Settings.llm = Anthropic(model="claude-sonnet-4-6")
Settings.embed_model = HuggingFaceEmbedding(model_name="all-MiniLM-L6-v2")

# Load documents and build index
documents = SimpleDirectoryReader("./documents").load_data()
index     = VectorStoreIndex.from_documents(documents)

# Query
query_engine = index.as_query_engine(similarity_top_k=5)
response = query_engine.query("What are the system requirements?")
print(response)
print(f"\nSources: {[n.node.metadata for n in response.source_nodes]}")
```

### Chat Engine — Conversational RAG

```python
# Stateful Q&A that remembers previous exchanges
chat_engine = index.as_chat_engine(
    chat_mode="condense_plus_context",
    verbose=True
)

response1 = chat_engine.chat("What is machine learning?")
response2 = chat_engine.chat("Can you give an example?")   # references previous context
response3 = chat_engine.chat("How does it differ from deep learning?")
```

### Advanced Indexing

```python
from llama_index.core import StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb

# Persist index to disk via ChromaDB
chroma_client = chromadb.PersistentClient(path="./chroma_storage")
chroma_collection = chroma_client.get_or_create_collection("docs")
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)

# Build and persist
index = VectorStoreIndex.from_documents(
    documents,
    storage_context=storage_context
)
# Next time, just load — no re-indexing needed:
# index = VectorStoreIndex.from_vector_store(vector_store)

# Router: choose between multiple indexes based on query
from llama_index.core.tools import QueryEngineTool
from llama_index.core.query_engine import RouterQueryEngine, LLMMultiSelector

tech_tool = QueryEngineTool.from_defaults(
    query_engine=tech_index.as_query_engine(),
    description="Technical documentation and API references"
)
faq_tool = QueryEngineTool.from_defaults(
    query_engine=faq_index.as_query_engine(),
    description="Frequently asked questions"
)

router_engine = RouterQueryEngine(
    selector=LLMMultiSelector.from_defaults(),
    query_engine_tools=[tech_tool, faq_tool]
)
response = router_engine.query("How do I authenticate?")
# Router decides which index to query based on the question
```

---

## LangChain — Best for Chains and Agents

LangChain excels at chaining LLM calls and building complex pipelines.

### LCEL — LangChain Expression Language

```python
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser

llm = ChatAnthropic(model="claude-sonnet-4-6")

# Simple chain: prompt | model | parser
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    ("user", "{input}")
])

chain = prompt | llm | StrOutputParser()
result = chain.invoke({"input": "What is RAG?"})
print(result)

# Chain with JSON output
json_prompt = ChatPromptTemplate.from_messages([
    ("system", "Extract information. Return valid JSON only."),
    ("user", "Extract name, age, city from: {text}")
])
json_chain = json_prompt | llm | JsonOutputParser()
data = json_chain.invoke({"text": "John Smith, 28, lives in NYC"})
# {'name': 'John Smith', 'age': 28, 'city': 'NYC'}
```

### RAG Chain

```python
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.runnables import RunnablePassthrough

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma.from_texts(texts=documents, embedding=embeddings)
retriever   = vectorstore.as_retriever(search_kwargs={"k": 5})

rag_prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer using only the context provided. If not in context, say so."),
    ("user", "Context:\n{context}\n\nQuestion: {question}")
])

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | rag_prompt
    | llm
    | StrOutputParser()
)

response = rag_chain.invoke("How do I configure the database?")
```

### LangChain Agents

```python
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

@tool
def search_web(query: str) -> str:
    """Search the web for current information."""
    return f"Search results for '{query}': [result1, result2]"

@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression."""
    try:
        return str(eval(expression))
    except:
        return "Invalid expression"

tools = [search_web, calculate]

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful research assistant."),
    MessagesPlaceholder("chat_history", optional=True),
    ("user", "{input}"),
    MessagesPlaceholder("agent_scratchpad"),
])

agent = create_tool_calling_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, max_iterations=10)

result = agent_executor.invoke({"input": "What is 15% of 2500? Also search for current Python version."})
print(result['output'])
```

---

## LangSmith — Observability and Debugging

```python
import os
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = "your_langsmith_api_key"
os.environ["LANGCHAIN_PROJECT"] = "my-rag-app"

# Now every LangChain call is automatically traced to LangSmith
# You can see: prompts sent, retrieved chunks, full chain execution
# Use to debug: which retrieval failed? which prompt caused hallucination?
response = rag_chain.invoke("user question here")
```

---

## Framework Comparison Summary

| Feature | LlamaIndex | LangChain |
|---|---|---|
| RAG focus | ⭐⭐⭐ specialized | ⭐⭐ good |
| Agent focus | ⭐⭐ adequate | ⭐⭐⭐ specialized |
| Learning curve | Low | Medium |
| Flexibility | Medium | High |
| Integrations | Many (data sources) | Very many (tools) |
| Best for | Document Q&A, search | Complex chains, agents |

**Practical advice:** Start with raw API calls (you learned in Lessons 22-25).
Add LlamaIndex when you need production RAG with many document sources.
Add LangChain when you need complex multi-step chains or agentic workflows.
Don't use frameworks for simple single-call applications.

---

## Summary

- LlamaIndex: minimal code for production RAG, great for document indexing and Q&A
- LangChain: composable chains (LCEL), extensive tool ecosystem, best for complex pipelines
- LangSmith: traces every call, essential for debugging production LLM applications
- Both frameworks abstract away boilerplate but add complexity and opacity
- Start simple (raw API) → add framework when complexity justifies it

---

## Check Your Understanding — Q&A

### Q1. You have a RAG application that works in development but gives wrong answers in production. How do LangSmith or LlamaIndex's tracing help?

**Answer:** Tracing records every step: which query was sent to the retriever, which chunks
were retrieved, what the exact prompt looked like (chunks + question), and the model's
response. This lets you see: "For this user question, the retriever returned these 5 chunks.
Chunk 3 has the right answer but chunk 1 is completely wrong. The model got confused by
chunk 1." Without tracing, you can only see the final output and guess what went wrong.
With tracing, you debug the exact step that failed.

---

### Q2. A user asks a complex question that requires information from both the technical docs and the FAQ. How would you handle this with LlamaIndex?

**Answer:** Use the RouterQueryEngine with multiple indexes. Create one index for technical docs
and one for FAQs. The Router (driven by an LLM) analyzes the question and decides which index(es)
to query. For complex questions spanning both, use LLMMultiSelector (can select multiple tools)
instead of LLMSingleSelector. The results from both indexes are combined in the final answer.
Alternatively, use a single merged index with metadata tags (source=tech or source=faq) and
filter at query time.

---

### Q3. Your LangChain LCEL chain works for English text but fails with special characters. How do you debug this?

**Answer:** Enable verbose mode (chain.invoke(..., config={"verbose": True})) to see every step.
Use LangSmith tracing to see the exact string at each pipeline stage. The special character
issue is likely at one of: (1) prompt template interpolation (f-string or .format escaping),
(2) JSON output parser failing on unescaped characters in the model output, (3) vector store
encoding issue during retrieval. The trace will show you exactly which component transforms
the text incorrectly. Fix: validate inputs, use proper escaping, or add a cleaning step in the chain.

---

### Q4. When would you choose to NOT use LangChain or LlamaIndex?

**Answer:** When the framework's abstractions don't match your use case: (1) You're making
a single API call with custom prompts — raw client is simpler, more readable. (2) You need
millisecond-level latency — framework overhead adds 10-50ms per call. (3) Your team is
unfamiliar with the framework — debugging abstracted errors takes more time than custom code.
(4) You need deterministic behavior — framework versions change, abstractions shift.
(5) Custom retrieval logic — frameworks assume standard patterns; non-standard retrieval is
easier to implement without fighting the framework's assumptions.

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
