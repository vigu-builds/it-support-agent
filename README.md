# AI IT Support Assistant (Agentic AI with LangGraph)

> **Capstone project** for the IIT Patna *Generative AI & Agentic AI for Developers* program (Batch 1).

A chat assistant for employee IT support. It searches a knowledge base with cited answers, looks up and
raises tickets, and checks service status. Built as an explicit LangGraph state machine, so every decision
and tool call is visible and testable.

## Highlights

- **Confirmation before writes:** a ticket is created only after the user approves a summary of it.
- **Identity lock:** once an employee ID is verified, it is fixed for the conversation, and another employee's ticket is not disclosed.
- **Duplicate check:** an open ticket for the same employee and category blocks a second one.
- **No guessing:** weak knowledge-base matches return "not found".
- **Offline tests:** 28 pytest tests run the real graph with a scripted LLM, with no API key.

## 1. Problem statement

Employees raise the same IT questions all day: *"How do I reset my VPN password?"*, *"What's happening with my
laptop ticket?"*, *"VPN is broken, please log a ticket"*. A human help desk spends a lot of time answering
documented questions, looking up ticket status and re-typing tickets, and often creates duplicate tickets.

## 2. Solution overview

A chat assistant that **understands the request, decides whether a tool is needed, picks the right tool,
fills its parameters, runs it against local data, and writes a grounded reply**. It is built as a LangGraph
state machine, so every step is explicit, testable and visible in the UI.

| Capability | How it works |
|---|---|
| Knowledge search | BM25 search over 10 Markdown KB articles; answer cites its sources, and it says "not found" instead of guessing |
| Ticket lookup | Reads the SQLite ticket DB for the verified employee, or one ticket by ID after an ownership check |
| Ticket creation | Validates fields (Pydantic), resolves the employee, blocks duplicates, **asks for confirmation**, then writes and returns a generated ticket ID |
| System status | Reads service health (VPN degraded, HR Portal maintenance, …) |
| Employee verification | Looks up an employee ID and keeps the profile in conversation state |
| Memory / state | LangGraph checkpointer keeps `messages`, `employee` and `pending_action` per conversation thread |
| Safety | Missing info is requested, never invented; duplicates are prevented; writes need an explicit "yes"; tool and LLM failures are handled; another employee's ticket is not disclosed, and identity is locked once verified |

## 3. Architecture

![Architecture](docs/architecture.png)

**Per-turn flow:** `route_request → (one tool node) → respond → END`

1. **`route_request` (intent / decision node).** It first checks the saved state for an unfinished action, deterministically:
   - the user answers *yes* or *no* to a ticket confirmation, or
   - the user supplies the employee ID that a pending lookup or ticket was waiting for.

   Otherwise the LLM, with `bind_tools()` (function calling), picks **one** tool and its arguments, or answers directly when no tool is needed.
2. **Conditional edge** (`select_route`) sends the state to the chosen node.
3. **Tool nodes** add details from state (for example the verified employee), validate, call the LangChain `@tool`,
   and append an entry to `trace`.
4. **`respond`** writes the final answer:
   - **Informational results** (KB, tickets, status, profile): the LLM writes a grounded answer from the tool JSON only, and marks what came from our systems separately from its own suggestions.
   - **Safety-critical results** (confirmation, duplicate, created ticket, missing info, errors): the reply comes from a template, so facts such as ticket IDs are exact.

The compiled graph exported by LangGraph itself (`docs/langgraph_graph.mmd` / `.png`):

![LangGraph](docs/langgraph_graph.png)

### State (`src/it_support_agent/state.py`)

| Key | Lifetime | Purpose |
|---|---|---|
| `messages` | conversation | chat history (`add_messages` reducer) |
| `employee` | conversation | verified employee profile, so the user isn't asked twice |
| `pending_action` | until finished | `{tool, args, awaiting: employee_id \| confirmation \| details}` for multi-turn slot filling |
| `route`, `tool_call`, `tool_result`, `direct_reply`, `trace` | one turn | routing decision, tool I/O, action log shown in the UI |

## 4. Technology stack

- **Python 3.10+**
- **LangGraph**: StateGraph, nodes, conditional edges, `InMemorySaver` checkpointer
- **LangChain**: `@tool`, `bind_tools` function calling, chat model abstraction
- **LLM**: OpenAI (default, `gpt-4o-mini`), Google Gemini, or **Ollama** (local, no key), selected in `.env`
- **Pydantic**: domain models and ticket validation
- **rank-bm25**: lexical retrieval for the knowledge base
- **SQLite** for tickets, **JSON** for employees and system status
- **Streamlit** chat UI; **pytest** tests with an offline scripted LLM

## 5. Project structure

```
it-support-agent/
├── app.py                     # Streamlit UI
├── cli.py                     # terminal chat
├── scripts/run_demo.py        # runs samples/sample_inputs.json and writes samples/sample_output.md
├── scripts/live_check.py      # live PASS/FAIL integration check with the real LLM
├── TESTING.md                 # testing notes
├── src/it_support_agent/
│   ├── config.py              # settings from .env (no hard-coded values)
│   ├── logging_config.py      # console + rotating file log (logs/agent.log)
│   ├── llm.py                 # provider factory: openai | gemini | ollama
│   ├── models.py              # Pydantic models, ID normalisation
│   ├── data_store.py          # EmployeeDirectory, TicketRepository (SQLite), SystemStatusService
│   ├── knowledge_base.py      # BM25 knowledge-base search
│   ├── tools.py               # 5 LangChain tools
│   ├── state.py               # LangGraph state schema
│   ├── prompts.py             # router + response prompts
│   ├── nodes.py               # graph nodes (router, tool nodes, respond)
│   ├── responses.py           # deterministic reply templates
│   ├── graph.py               # StateGraph wiring
│   └── agent.py               # SupportAgent facade: chat(thread_id, message)
├── data/
│   ├── employees.json         # 8 sample employees
│   ├── seed_tickets.json      # 6 sample tickets (seeded into data/tickets.db on first run)
│   ├── system_status.json     # 7 services
│   └── knowledge_base/        # 11 IT help articles (Markdown + front-matter)
├── samples/                   # sample inputs and generated sample output
├── docs/                      # architecture diagrams
└── tests/                     # 28 tests, run offline with a scripted LLM
```

## 6. Setup

```bash
git clone <this-repo> && cd it-support-agent
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # Windows: copy .env.example .env
# edit .env: set LLM_PROVIDER and the matching key
```

### Environment variables

| Variable | Required | Default | Notes |
|---|---|---|---|
| `LLM_PROVIDER` | yes | `openai` | `openai`, `gemini` or `ollama` |
| `OPENAI_API_KEY` | if openai | - | |
| `OPENAI_MODEL` | no | `gpt-4o-mini` | any tool-calling chat model |
| `GOOGLE_API_KEY` | if gemini | - | |
| `GEMINI_MODEL` | no | `gemini-3.8-flash` | any current Gemini model with function calling (see ai.google.dev/gemini-api/docs/models) |
| `OLLAMA_MODEL` / `OLLAMA_BASE_URL` | if ollama | `qwen2.5:7b` / `http://localhost:11434` | pick a model with tool-calling support, e.g. `qwen2.5`, `llama3.1` |
| `DATABASE_PATH`, `DATA_DIR`, `LOG_DIR`, `LOG_LEVEL` | no | see `.env.example` | |
| `KB_TOP_K`, `KB_MIN_SCORE`, `MIN_DESCRIPTION_LENGTH` | no | `2`, `2.0`, `10` | retrieval and validation tuning |

**No API key?** Install [Ollama](https://ollama.com), run `ollama pull qwen2.5:7b`, and set `LLM_PROVIDER=ollama`.

## 7. How to run

```bash
streamlit run app.py          # web UI at http://localhost:8501
python cli.py                 # terminal chat
python scripts/run_demo.py    # scripted demo -> samples/sample_output.md
python scripts/live_check.py  # PASS/FAIL check against the real LLM (--delay 12 on free tiers)
pytest                        # 28 offline tests (no API key needed)
```

See **[TESTING.md](TESTING.md)** for more on testing.

The ticket database is created and seeded automatically. To reset it, delete `data/tickets.db`.

In the UI:

- **Conversation:** "New conversation" resets memory (new thread ID).
- **Sidebar:** shows the verified employee, any pending action, and that employee's live ticket table.
- **Agent actions:** every reply has an "Agent actions" expander with the route taken, the tool arguments and the raw tool result.

## 8. Sample inputs

Sample employees: `EMP1001` Ananya (Finance), `EMP1024` Karthik (Engineering, has an in-progress laptop ticket),
`EMP1042` Arjun (Sales, has an open VPN ticket), `EMP1058` Fatima (Marketing, no tickets).

The scripted scenarios are in `samples/sample_inputs.json`:

| # | Conversation | Demonstrates |
|---|---|---|
| 1 | "How do I reset my VPN password?" | knowledge search + citations |
| 2 | "I have a VPN issue." → "EMP1024." → "Yes, please check my existing tickets." | a multi-turn conversation with state |
| 3 | "My Outlook is not syncing… Please raise a ticket." → "EMP1001" → "yes" | slot filling, confirmation, ticket ID generation |
| 4 | "EMP1042" → "My VPN keeps disconnecting… Please raise a ticket." | duplicate prevention |
| 5 | "Is the VPN down right now?" → "How do I book a conference room in the Oslo office?" | system status + honest "not found" |
| 6 | "EMP1024" → "What is the status of ticket TCK-10003?" | privacy guard (ticket belongs to someone else) |

## 9. Sample outputs

`samples/sample_output.md` is the transcript produced by `python scripts/run_demo.py` with a real LLM.
It shows each user message, the graph path taken, the tools called with their arguments, and the reply.

Abridged expected behaviour for scenario 3:

```
User: My Outlook is not syncing new emails since yesterday morning. Please raise a ticket.
  graph path: router → create_ticket (validate) → respond        status: needs_info
Assistant: To raise a ticket, I need your employee ID (format EMP1234). Could you share it?

User: EMP1001
  graph path: router (resumed pending action) → create_ticket (validate) → respond   status: awaiting_confirmation
Assistant: Here is the ticket I am about to raise: … Shall I create it? Reply yes to confirm or no to cancel.

User: yes
  graph path: router → create_ticket (execute) → respond         status: success
Assistant: Your ticket TCK-10007 has been created. …
```

## 10. Key design decisions

1. **LangGraph router + dedicated tool nodes, not a free-running ReAct loop.** One explicit decision per turn
   gives predictable behaviour, clear conditional routing and a place to add validation around every tool.
2. **Deterministic handling of follow-ups.** Answers such as "yes", "no" or "EMP1024" to a pending action are
   resolved from state without asking the LLM again. This is cheaper, faster and cannot be misread by a small model.
3. **Human-in-the-loop before writes.** A ticket is only written after the user confirms a summary of it.
   `create_ticket` also re-validates inside the tool (defence in depth).
4. **Templates for safety-critical replies, LLM for explanations.** Ticket IDs, duplicates and confirmations
   are never paraphrased by the model. KB and ticket answers are generated only from the tool JSON, with
   retrieved facts and suggestions labelled separately, and sources are appended by code.
5. **BM25 instead of embeddings for the KB.** The IT vocabulary is keyword-heavy (VPN, Outlook, MFA), the corpus
   is small, and BM25 needs no model download, so the project runs fully offline. An absolute and a relative
   score threshold turn weak matches into "not found".
6. **Provider-agnostic LLM.** The same graph runs on OpenAI, Gemini or local Ollama. Tool results are kept in
   state rather than as `ToolMessage`s, so the history stays valid for every provider.
7. **Testability.** Services are injected, and the test suite drives the real graph with a scripted chat model,
   so all flows (including LLM outage and missing data files) are verified without API keys.

## 11. Limitations and next steps

- One tool per turn. Compound requests ("check VPN status and my tickets") are handled over two turns.
- `InMemorySaver` keeps memory only while the app is running. Swap in `SqliteSaver` for persistent memory.
- Identity is "verified" by knowing an employee ID, and is then locked for the conversation (switching needs "New conversation"). A real system would use SSO.
- Duplicate detection is per employee and category. It does not compare meaning, so two different VPN problems count as duplicates.
- The KB uses lexical search only. Hybrid search (BM25 + embeddings) would handle synonyms better.
- Free-tier LLM keys are rate limited. Calls are retried with backoff (`LLM_MAX_RETRIES`), but a busy free tier slows replies.
- No ticket update or close tool yet. Tickets are not assigned to technicians.

## 12. Security

API keys are read from `.env`, which is git-ignored. Only `.env.example` is committed.

## Background

The company, employees and tickets are fictional sample data.
