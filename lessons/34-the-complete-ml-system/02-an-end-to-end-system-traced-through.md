# 34.2 — An End-to-End System, Traced Through

**One-sentence idea:** a real AI product is a single user question passing through a long chain of the exact pieces this course taught, in order, each one handing off to the next.

**Builds on:** [34.1 — Every Piece You've Learned, on One Page](01-every-piece-youve-learned-on-one-page.md)

## The picture — one customer question, all the way through

```
 USER: "My smart lock won't connect to WiFi after the firmware update. Can you fix it?"
   │
   ▼
 ┌───────────────────────────── OFFLINE, BEFORE THIS REQUEST EVER ARRIVES ─────────────────────────────┐
 │  DATA PIPELINE                      EMBEDDING MODEL                     VECTOR DATABASE              │
 │  support tickets, manuals,    ──▶   turns every doc chunk        ──▶   stores chunk + vector,        │
 │  changelogs, ETL'd nightly          into a vector (21.1, 25.3)         indexed for nearest-neighbor   │
 │  (29-data-pipelines.md)                                                search (23.1, 23.2)            │
 │                                                                                                        │
 │  BASE LLM  ──▶  FINETUNED on this company's support transcripts (26.1, 26.3 LoRA) ──▶  DEPLOYED MODEL │
 │  (20.1 pretraining)   (experiment-tracked: 30-experiment-tracking.md)                                  │
 └────────────────────────────────────────────────────────────────────────────────────────────────────────┘
   │
   ▼
 1. REQUEST HITS SERVING LAYER  ──  load balancer, API in front of the model (31-model-serving.md)
   │
   ▼
 2. EMBED THE QUESTION  ──  same embedding model as above, turns question into a query vector (21.1)
   │
   ▼
 3. RETRIEVE  ──  nearest-neighbor search in the vector DB pulls the top-k relevant doc chunks
                   ("WiFi reset after firmware update" troubleshooting page) (23.2, 25.2)
   │
   ▼
 4. CONSTRUCT THE PROMPT  ──  system prompt + retrieved chunks + user's question + chat history
                                (24.1, 24.3, 25.4)
   │
   ▼
 5. LLM INFERENCE  ──  the finetuned model reads the prompt, predicts tokens one at a time (20.1, 22.2)
   │
   ▼
 6. AGENT DECIDES: answer directly, OR call a tool?  ──  "check device status" needs live data,
                    not a doc chunk — that's a job for a tool call, not retrieval (27.2, 27.3)
   │                                          │
   │ (no tool needed)                        ▼ (tool needed)
   │                              TOOL CALL: query_device_status(device_id) → real API
   │                              returns "device offline since firmware v4.2" ──▶ fed back
   │                              into the prompt as a new turn (27.2, "agent loop": 27.3)
   │                                          │
   ▼                                          ▼
 7. FINAL ANSWER STREAMED BACK TO USER  ──  "Your lock lost its WiFi connection after the
    v4.2 update — hold the reset button 10s, then reconnect in the app."
   │
   ▼
 8. LOGGING & MONITORING  ──  log the question, retrieved chunks, tool calls, answer, and (later)
    whether the user marked it resolved (32-ml-monitoring.md)
   │
   ▼
 9. FEEDBACK LOOP  ──  unresolved tickets and bad ratings get flagged, added to the next
    finetuning dataset, retrained, re-evaluated, redeployed — back to the top (32.2, 32.3, 30)
```

## Walking the trace, piece by piece

- **Before the request even exists**, someone built and is maintaining three things: a **data pipeline** turning support docs into clean text ([29.1](../29-data-pipelines/01-what-a-data-pipeline-actually-does.md)), an **embedding index** of that text ([23.1](../23-vector-databases/01-why-searching-by-meaning-needs-vectors.md)), and a **finetuned LLM** that knows this company's voice and product ([26.1](../26-finetuning-llms/01-when-finetuning-beats-better-prompting.md), [26.3](../26-finetuning-llms/03-lora.md) LoRA specifically, so full-scale retraining wasn't needed).
- **The question arrives** at a serving layer designed for acceptable latency under real traffic ([31.1](../31-model-serving/01-getting-a-trained-model-into-production.md)) — this is the same "training vs. inference" split from [1.4](../01-ml-mindset/04-training-vs-inference.md): everything before this point was training-time work, everything from here on is inference-time.
- **Retrieval happens before generation**, because the base model was pretrained on the general internet ([20.1](../20-pretraining-and-finetuning/01-what-pretraining-actually-trains-on.md)), not on this company's firmware changelog — RAG exists precisely to hand the model facts it never saw during training ([25.1](../25-rag/01-why-llms-need-outside-knowledge.md)).
- **The prompt is assembled, not just typed** — system instructions, retrieved context, and the user's actual words are three separate ingredients stitched into the one string the model reads ([24.3](../24-prompt-engineering/03-system-prompts-vs-user-prompts.md)).
- **Inference is the forward pass** from [12.4](../12-neural-networks-from-scratch/04-the-forward-pass-step-by-step.md), scaled up to a transformer stack of self-attention blocks ([19.2](../19-transformers/02-inside-one-transformer-block.md)) — one token predicted at a time, each one appended and fed back in.
- **The agent loop is what makes this more than a chatbot** — the same model, but allowed to notice "I don't have live device status, I need to call a tool," act on that, observe the result, and continue — the plan/act/observe loop from [27.3](../27-ai-agents/03-the-agent-loop.md).
- **Nothing about this system is monitored by luck.** Every question, retrieval, tool call, and outcome is logged, exactly as [32.3](../32-ml-monitoring/03-what-to-actually-monitor-in-production.md) said it must be — because a support bot silently getting worse as firmware v4.3 ships and nobody re-indexes the docs is the RAG-era version of the data drift problem.
- **The loop closes.** Bad answers become training signal for the next finetune, tracked properly ([30.2](../30-experiment-tracking/02-what-to-log-for-every-run.md)) so the team knows which change actually helped — this is the MLOps flywheel: data feeds training feeds deployment feeds monitoring feeds new data.

## From words to math

```
 chunk_vector  = embed(doc_chunk)                         offline, once per document (21.1, 25.3)
 query_vector  = embed(user_question)                     online, once per request   (21.1)
 top_k = argmax_k cosine_similarity(query_vector, chunk_vectors)   retrieval step      (23.2)
 prompt = system ⊕ top_k_chunks ⊕ history ⊕ question       string concatenation        (24.3, 25.4)
 P(next_token | prompt_so_far)                             what the LLM computes        (20.1, 22.2)
 action = policy(prompt, available_tools)                  agent's plan/act/observe     (27.2, 27.3)
 alert if metric(t) drifts beyond SE-based threshold        monitoring trigger          (32.2, 10.4)
```

**Check yourself:** In this trace, which single step would break first if someone updated the support documentation but forgot to re-run the embedding pipeline on the new docs — and why would the model's *answers* look fine even though its *knowledge* is now stale?

**Next:** [34.3 — Where to Go From Here](03-where-to-go-from-here.md)
