# Atlas — Autonomous Personal AI Assistant

![tests](https://github.com/mayank670/atlas-assistant/actions/workflows/tests.yml/badge.svg)

A **locally hosted** personal assistant that plans multi-step tasks, remembers you across
sessions, works with your documents, schedules reminders, executes tools, and runs
**sandboxed skills** — built with **LangGraph** (agent orchestration) and **MCP** (Model
Context Protocol, for both consuming and exposing tools). No data leaves your machine.

## Features

| Capability | How it works |
|---|---|
| **Task planning** | A planner node decomposes complex requests into ordered steps; an executor works each step with tools; a reflection node verifies the request was satisfied and can re-plan. |
| **Persistent memory** | SQLite + vector embeddings. Relevant memories are recalled into every turn (similarity × importance × recency). Durable facts are auto-extracted after each exchange; near-duplicates are merged. Conversation threads persist via the LangGraph SQLite checkpointer. |
| **Document handling** | Ingest PDF, DOCX, HTML, Markdown, text, CSV, JSON, code (files or whole folders) → paragraph-aware chunking → semantic search with source citations. SHA-256 de-duplication. |
| **Scheduling** | One-off (ISO datetime) and recurring (cron) reminders via APScheduler, stored in SQLite so they survive restarts; reminders missed while offline fire on start-up. A persistent to-do list with priorities and due dates. |
| **Tool execution** | 23 built-in tools + any number of external MCP servers (stdio or HTTP). Sensitive tools pause the graph for **human approval** (LangGraph `interrupt`). File tools are confined to `workspace/`. |
| **Sandboxed skills** | Plug-in skills (`skills/<name>/skill.json + main.py`) and ad-hoc Python run in an isolated interpreter with an audit-hook policy, time/memory/output limits, and an optional Docker backend. The agent can author new skills for itself. |
| **MCP server** | The assistant itself is an MCP server, so Claude Desktop, IDEs or other agents can use its memory, documents, tasks, reminders, skills and the full agent (`ask_assistant`). |

## Architecture

```
                ┌──────────────────────────── LangGraph StateGraph ────────────────────────────┐
 user ─► CLI ─► │ load_context ─► planner ─► executor ⇄ tools ─► advance_step ─► reflect ─► memory_writer │ ─► answer
                │   (recall       (JSON        (LLM with    (approval       │ more steps?   │ re-plan?        │
                │   memories,     plan)        bound tools)  interrupt)     └──► executor ◄─┘                 │
                │   reminders,                                                                               │
                │   tasks)                    AsyncSqliteSaver checkpointer (threads, interrupts)            │
                └────────────────────────────────────────────────────────────────────────────────────────────┘
                                   │ tools
     ┌──────────────┬──────────────┼──────────────┬──────────────┬───────────────────┐
  MemoryStore  DocumentStore   TaskStore   ReminderScheduler  SkillRegistry ─► Sandbox    MCP client ─► external MCP servers
        └──────────────┴── SQLite (data/assistant.db) + numpy vectors ──┘          (process | docker)

  MCP server (assistant/mcp_server.py) exposes the same Runtime to other MCP clients.
```

| Module | Responsibility |
|---|---|
| `assistant/graph.py` | State, prompts, nodes and routing of the agent graph |
| `assistant/agent.py` | `Assistant` façade: checkpointer, MCP tool loading, interrupt/approval loop |
| `assistant/tools.py` | Built-in LangChain tools |
| `assistant/memory.py` | Long-term memory with weighted semantic recall |
| `assistant/documents.py` | Text extraction, chunking, indexing, search |
| `assistant/scheduler.py` / `tasks.py` | Reminders and to-dos |
| `assistant/sandbox.py` / `skills.py` | Isolated execution and the skill plug-in system |
| `assistant/mcp_client.py` / `mcp_server.py` | MCP in both directions |
| `assistant/embeddings.py` / `llm.py` | Local model backends (Ollama / OpenAI-compatible) with offline fallback |

## Setup (Windows, everything on D:)

```powershell
cd D:\8th_sem_pr\project
powershell -ExecutionPolicy Bypass -File setup.ps1
```

The script creates `.venv`, installs requirements, sets `OLLAMA_MODELS` and `PIP_CACHE_DIR`
to a `.cache` folder next to the project, and pulls the models if Ollama is installed.
Then check everything with:

```powershell
.venv\Scripts\python -m assistant doctor
```

**Models.** Install [Ollama](https://ollama.com/download), then:
```
ollama pull qwen2.5:7b-instruct     # chat + tool calling (alternatives: llama3.1:8b, qwen2.5:3b for low RAM)
ollama pull nomic-embed-text        # embeddings
```
Any OpenAI-compatible local server works too (LM Studio, llama.cpp, vLLM): set
`ASSISTANT_LLM_PROVIDER=openai` and `ASSISTANT_LLM_BASE_URL` in `.env`. All settings are in
[.env.example](.env.example). Without an embedding model the assistant falls back to a
built-in hashing embedder. When the embedding model changes, stored items are re-embedded
automatically at the next start (or run `python -m assistant reindex`).

**Memory use:** Atlas asks Ollama for a 16K-token context window (`ASSISTANT_LLM_NUM_CTX`),
enough for the system prompt, 23 tool definitions and the conversation. On an 8 GB machine
use `qwen2.5:3b` and `ASSISTANT_LLM_NUM_CTX=8192`.

## Usage

```powershell
.venv\Scripts\python -m assistant              # chat
.venv\Scripts\python -m assistant -v           # show plan, tool calls, reflection
.venv\Scripts\python -m assistant --thread work
.venv\Scripts\python -m assistant ingest D:\notes
.venv\Scripts\python -m assistant doctor     # check Ollama, models, sandbox, skills
.venv\Scripts\python -m assistant mcp-server   # stdio MCP server
.venv\Scripts\python -m assistant.mcp_server --http --port 8765
```

After `pip install -e .` the same commands are available as `atlas`, `atlas doctor`, and so on.

In-chat commands: `/tasks /reminders /memories /forget ID /docs /ingest PATH /skills /tools /thread NAME /verbose /quit`.

Example requests:
- *"I'm vegetarian and I prefer meetings after 11am."* → saved to memory, used later.
- *"Index workspace/project_notes.md and tell me when the demo is, then remind me a week before."* → planner: ingest → search → compute date → schedule reminder.
- *"Every weekday at 8:30 remind me to check email."* → cron reminder `30 8 * * mon-fri`.
- *"Convert 26.2 miles to km and add 'register for marathon' as a high-priority task."*
- *"Create a skill that computes BMI from weight and height, then use it for 70 kg / 1.75 m."* → asks approval for `create_skill`, then runs it in the sandbox.

### Connecting MCP servers
Edit [mcp_servers.json](mcp_servers.json) (same format as Claude Desktop's config). Tools are namespaced as `server__tool`.

### Using Atlas from Claude Desktop
```json
{ "mcpServers": { "atlas": {
    "command": "D:\\8th_sem_pr\\project\\.venv\\Scripts\\python.exe",
    "args": ["-m", "assistant", "mcp-server"],
    "cwd": "D:\\8th_sem_pr\\project" } } }
```

## Writing a skill

```
skills/bmi/skill.json
{ "name": "bmi", "description": "Body-mass index", "entry": "main.py",
  "parameters": {"type": "object",
                 "properties": {"kg": {"type": "number"}, "m": {"type": "number"}},
                 "required": ["kg", "m"]},
  "permissions": {"network": false}, "timeout": 5 }

skills/bmi/main.py
def run(params):
    return {"bmi": round(params["kg"] / params["m"] ** 2, 1)}
```
Skills receive validated parameters and return JSON-serialisable data. Only the standard library is available.

## Security model

| Layer | Protection |
|---|---|
| Human-in-the-loop | `write_file`, `create_skill`, `delete_memory`, `delete_document` require approval (configurable). Over MCP (no human present) they are refused. |
| Workspace jail | `read_file`, `write_file` and `list_workspace` refuse anything outside `workspace/`. (`ingest_document` may read any path you give it, read-only, so you can index files where they are.) |
| Sandbox (process) | Fresh temp dir per run, copy of only the skill's own files; `python -I -S -B` (no site-packages, env scrubbed); PEP 578 audit hooks block sockets, subprocess/exec/spawn, ctypes/FFI, registry, reads outside the run dir and stdlib, and writes, deletes or listings outside the run dir; wall-clock timeout; output cap; memory cap via a Job Object (Windows) or rlimits (POSIX). |
| Sandbox (docker) | `ASSISTANT_SANDBOX_BACKEND=docker`: `--network none`, read-only rootfs, memory/pid/CPU caps, all capabilities dropped. |

Audit hooks are defence in depth, not a hard boundary against a determined attacker. Use the
Docker backend for code you don't trust.

## Tests

```powershell
.venv\Scripts\python -m pytest -q
```
56 tests run on every push (GitHub Actions, Windows and Linux). They cover the memory, documents, tasks, scheduler (including restart catch-up), the
sandbox policy (network, subprocess, FFI, file escapes, timeouts, env leaks), skills, MCP (in
process and a real stdio client/server round trip), and the agent graph end to end with a
scripted LLM (tool loop, multi-step planning, reflection and re-planning, approval approve/deny,
auto-memory, thread persistence, tool budget), plus regression tests for every fixed bug
(long plans vs. the recursion limit, history trimming, multi-process reminders, stale vectors,
the sandbox memory cap, and CLI error handling).

## Changelog

**0.2.0**
- Ollama context window set explicitly (16K); before, Ollama's 2–4K default silently cut off the system prompt and tool list.
- Long requests no longer lose the user's message when history is trimmed.
- Recursion limit computed from the settings; a full 6-step plan could crash with `GraphRecursionError`.
- Reminders: MCP server no longer consumes them silently; changes from other processes sync every 30 s; each firing is delivered once.
- Embedding-model changes re-embed stored data automatically.
- `run_skill` and `create_skill` accept JSON objects, which local models produce more reliably.
- MCP servers time out after 30 s instead of hanging startup.
- New `doctor` command; slash-command errors no longer end the chat session; `atlas` console command; CI on Windows and Linux.
