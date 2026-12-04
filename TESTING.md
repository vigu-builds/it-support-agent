# Testing & Submission Checklist

Work through the sections in order and tick each box. Most steps take a minute or two.

---

## 0. Pre-flight (5 min)

- [ ] Python 3.10 or newer: `python --version`
- [ ] Create and activate a virtual environment
  ```bash
  python -m venv .venv
  source .venv/bin/activate        # Windows: .venv\Scripts\activate
  pip install -r requirements.txt
  ```
- [ ] Create `.env` from the template: `cp .env.example .env` (Windows: `copy .env.example .env`)
- [ ] Fill in **one** provider in `.env`:

  | Provider | Set in `.env` | Notes |
  |---|---|---|
  | OpenAI (recommended) | `LLM_PROVIDER=openai`, `OPENAI_API_KEY=sk-…` | `OPENAI_MODEL=gpt-4o-mini` is cheap. The full test costs a few cents. |
  | Gemini | `LLM_PROVIDER=gemini`, `GOOGLE_API_KEY=…`, `GEMINI_MODEL=<current model>` | Check the model name on aistudio.google.com |
  | Ollama (no key) | `LLM_PROVIDER=ollama`, `OLLAMA_MODEL=qwen2.5:7b` | First run `ollama pull qwen2.5:7b`. It's slower, and tool choice is less reliable. |

- [ ] Make sure `.env` is **not** tracked by git: `git status` must not list `.env`

## 1. Automated tests: offline, no key needed (1 min)

```bash
pytest
```
- [ ] Expected result: `28 passed`

These tests run the real LangGraph graph with a scripted stand-in model. They prove the routing, state, validation and safety logic work.

## 2. Live integration check with the real LLM (3 min)

```bash
python scripts/live_check.py
```
- [ ] The first line shows the provider and model you expect
- [ ] Expected result: `Result: 16 passed, 0 failed`

For each turn, the script checks which tool the model chose, the result status and key text in the reply:

| Scenario | What must happen |
|---|---|
| KB search | `search_knowledge_base` → success, reply cites **KB-001** |
| Brief's multi-turn example | "I have a VPN issue." → "EMP1024." verifies **Karthik** → "Yes…" lists **TCK-10001** |
| Ticket creation | asks for employee ID → shows summary with "Shall I create it?" → "yes" creates **TCK-…** |
| Duplicate prevention | EMP1042 + VPN ticket → **duplicate**, shows TCK-10003, nothing created |
| System status | `check_system_status` → VPN **Degraded** |
| Hallucination guard | Oslo conference room → **not found**, no made-up answer |
| Privacy guard | EMP1024 asks for TCK-10003 → **access_denied** |
| Cancel | draft ticket → "no" → **cancelled**, nothing created |

If any turn prints **FAIL**, the output shows the path the agent took and its reply. Common causes are covered in section 6. The script uses a throw-away database, so your `data/tickets.db` is never touched.

## 3. Generate the sample output for submission (2 min)

```bash
python scripts/run_demo.py
```
- [ ] `samples/sample_output.md` is created
- [ ] Open it and read it through. Every reply should make sense, with no errors and no invented ticket IDs.
- [ ] Commit it: `git add samples/sample_output.md && git commit -m "docs: add sample output"`

## 4. Manual UI test in Streamlit (10 min, which doubles as demo rehearsal)

```bash
streamlit run app.py        # opens http://localhost:8501
```

**UI basics**
- [ ] The page loads without a red error box
- [ ] The sidebar shows the model name, the thread ID and "Employee not verified yet"
- [ ] The "Try asking" buttons send their example question

**Functional flows.** Click **New conversation** before each one.

| # | Type | Check |
|---|---|---|
| 1 | How do I reset my VPN password? | The answer lists steps, a **Sources:** section shows KB-001, and "Agent actions" shows `search_knowledge_base` |
| 2 | I have a VPN issue. → EMP1024. → Yes | Asks for your ID, then greets Karthik and shows his profile in the sidebar. After "Yes" it lists TCK-10001 **without asking for the ID again** |
| 3 | My Outlook is not syncing since yesterday. Please raise a ticket. → EMP1001 → yes | Asks for the ID, then shows a summary and asks yes/no. The sidebar says "Pending … confirmation". After "yes" it gives a new TCK ID, and the sidebar ticket table lists the new ticket |
| 4 | EMP1042 → My VPN keeps disconnecting, please raise a ticket | Says you already have **TCK-10003** open and creates **no** new ticket |
| 5 | Is the VPN down right now? | Reports VPN as Degraded with incident INC-2231 |
| 6 | How do I book a conference room in Oslo? | Says it couldn't find this and offers a ticket. It must **not** invent steps |
| 7 | EMP1024 → What is the status of ticket TCK-10003? | Refuses because the ticket belongs to another employee |
| 8 | EMP1058 → My laptop screen flickers, raise a ticket → no | Replies "cancelled" and the ticket table stays empty |
| 9 | EMP1024 → What's the weather today? | A short polite reply that steers back to IT support, with no tool called |

**State and reset**
- [ ] After **New conversation** the chat is empty, the employee is cleared, and a new thread ID is shown
- [ ] While verified as EMP1024, typing `EMP1042` gives an "already verified" refusal (identity lock)

**Error handling**
- [ ] Stop the app, set a wrong key (`OPENAI_API_KEY=sk-wrong`) and restart. Asking a question shows a friendly "could not be reached" message, not a crash
- [ ] Remove the key completely and restart. The page shows "LLM configuration problem: OPENAI_API_KEY is not set"
- [ ] Put the correct key back

**Logging**
- [ ] `logs/agent.log` exists and shows the user message, the graph path and each tool call

## 5. Submission checklist

**Repository contents**
- [ ] Source code: `src/`, `app.py`, `cli.py`, `scripts/`
- [ ] `README.md` with architecture, setup, env vars, how to run, samples, design decisions and limitations
- [ ] `requirements.txt` and `.env.example`, with **no real keys** in either
- [ ] Sample data in `data/`: employees, seed tickets, system status and 11 KB articles
- [ ] Sample input and output: `samples/sample_inputs.json` and `samples/sample_output.md` (from step 3)
- [ ] Architecture diagram: `docs/architecture.png`
- [ ] Tests: `tests/`
- [ ] Not included: `.env`, `.venv/`, `data/*.db`, `logs/`

**Push to GitHub**
```bash
git remote add origin https://github.com/<you>/it-support-agent.git
git push -u origin main
```
- [ ] Open the repo in a browser and confirm the README renders with both diagrams
- [ ] Search the repo for `sk-`: there should be no matches except the placeholder in `.env.example`

**Presentation**
- [ ] Replace `[GitHub link]` on the last slide of the deck
- [ ] Download the deck as PowerPoint or PDF if you're submitting offline
- [ ] Record a 5–8 minute demo following the deck's demo slide (flows 1–7 above). Keep the "Agent actions" expander open for at least one flow

**Explain it, as the evaluators will ask**
- [ ] Where is the state defined, and what persists across turns? (`state.py`: `messages`, `employee`, `pending_action`)
- [ ] How does routing work? (`route_request` → `select_route` conditional edge)
- [ ] How does the LLM choose a tool? (`bind_tools` function calling in `nodes.route_request`)
- [ ] Why not a ReAct loop? (validation and confirmation around every action; deterministic and testable)
- [ ] How do you prevent hallucinated answers? (grounded prompt, templates for exact facts, KB score threshold)

## 6. Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError` | Activate the venv and run `pip install -r requirements.txt` |
| "LLM configuration problem" | The `.env` file is missing, or `LLM_PROVIDER` doesn't match the key you set |
| "could not be reached (AuthenticationError…)" | Wrong or expired API key |
| "could not be reached (NotFoundError…)" | The model name doesn't exist. Update `OPENAI_MODEL` or `GEMINI_MODEL` |
| `429 RESOURCE_EXHAUSTED` or `503 UNAVAILABLE` (Gemini free tier allows only a few requests per minute) | The agent now retries automatically and waits the time the API suggests. For the full check run `python scripts/live_check.py --delay 12`. In the demo, pause briefly between messages, or use a paid or higher-quota key |
| Live check: wrong tool on one turn | Rerun once (models vary). If it fails again, send the FAIL output so the router prompt in `prompts.py` can be adjusted |
| Ollama answers directly instead of calling tools | Use a larger tool-calling model (`qwen2.5:7b`, `llama3.1:8b`) or switch to OpenAI for the demo |
| New tickets start at a high number | Delete `data/tickets.db`. It reseeds on the next start |
| Port 8501 already in use | `streamlit run app.py --server.port 8502` |
