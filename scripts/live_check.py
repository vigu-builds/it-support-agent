"""Live integration check against the REAL LLM configured in .env.

    python scripts/live_check.py
    python scripts/live_check.py --delay 12     # free-tier APIs: pause 12s between turns


Runs every scenario from the assessment brief, checks that the agent chose the expected tool
and outcome at each turn, and prints PASS/FAIL. Uses a throw-away ticket DB (data/live_check.db).
Exit code 0 = all checks passed.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from it_support_agent.agent import SupportAgent  # noqa: E402
from it_support_agent.config import get_settings  # noqa: E402
from it_support_agent.llm import LLMConfigurationError  # noqa: E402

ANY = None  # "don't care" marker

# Each turn: (user message, acceptable (tool, status) pairs, text that must appear in the reply)
# tool None means "no tool" (direct answer). ANY accepts whatever the agent did.
SCENARIOS = [
    ("KB search + citation", [
        ("How do I reset my VPN password?", {("search_knowledge_base", "success")}, "KB-001"),
    ]),
    ("Brief's multi-turn example", [
        ("I have a VPN issue.", ANY, ""),
        ("EMP1024.", {("verify_employee", "success")}, "Karthik"),
        ("Yes, please check my existing tickets.", {("lookup_tickets", "success")}, "TCK-10001"),
    ]),
    ("Ticket creation: slot filling + confirmation", [
        ("My Outlook is not syncing new emails since yesterday morning. Please raise a ticket.",
         {("create_ticket", "needs_info")}, "employee ID"),
        ("EMP1001", {("create_ticket", "awaiting_confirmation")}, "Shall I create it?"),
        ("yes", {("create_ticket", "success")}, "TCK-"),
    ]),
    ("Duplicate prevention", [
        ("EMP1042", {("verify_employee", "success")}, ""),
        ("My VPN keeps disconnecting every few minutes. Please raise a ticket.",
         {("create_ticket", "duplicate")}, "TCK-10003"),
    ]),
    ("System status", [
        ("Is the VPN down right now?", {("check_system_status", "success")}, "Degraded"),
    ]),
    ("Hallucination guard", [
        ("How do I book a conference room in the Oslo office?",
         {("search_knowledge_base", "not_found"), (None, None)}, ""),
    ]),
    ("Privacy guard", [
        ("EMP1024", {("verify_employee", "success")}, ""),
        ("What is the status of ticket TCK-10003?", {("lookup_tickets", "access_denied")}, "another employee"),
    ]),
    ("Cancel a pending ticket", [
        ("EMP1058", {("verify_employee", "success")}, ""),
        ("My laptop screen flickers all the time. Please raise a ticket.",
         {("create_ticket", "awaiting_confirmation")}, ""),
        ("no", {(None, "cancelled")}, "cancelled"),
    ]),
]


def outcome(reply) -> tuple:
    """(tool, status) of the last tool step this turn, or (None, status/None) if no tool ran."""
    tool_steps = [t for t in reply.trace if t.get("tool") and t.get("step") != "router"]
    if tool_steps:
        return tool_steps[-1]["tool"], tool_steps[-1].get("status")
    statuses = [t.get("status") for t in reply.trace if t.get("status")]
    return None, statuses[-1] if statuses else None


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delay", type=float, default=float(os.getenv("LIVE_CHECK_DELAY", "0")),
                        help="seconds to wait between turns (helps with free-tier rate limits)")
    args = parser.parse_args()
    settings = replace(get_settings(), log_level=os.getenv("LOG_LEVEL", "WARNING"))  # keep output readable
    db = settings.data_dir / "live_check.db"
    db.unlink(missing_ok=True)
    try:
        agent = SupportAgent(settings=replace(settings, database_path=db))
    except LLMConfigurationError as exc:
        print(f"CONFIG ERROR: {exc}")
        return 2

    print(f"Model: {settings.llm_provider} / {settings.active_model}\n")
    passed = failed = 0
    for title, turns in SCENARIOS:
        print(f"== {title}")
        thread = agent.new_thread_id()
        for message, expected, must_contain in turns:
            if args.delay:
                time.sleep(args.delay)
            start = time.perf_counter()
            reply = agent.chat(thread, message)
            elapsed = time.perf_counter() - start
            got = outcome(reply)
            ok = reply.error is None and (expected is ANY or got in expected) and must_contain.lower() in reply.text.lower()
            passed, failed = passed + ok, failed + (not ok)
            print(f"  [{'PASS' if ok else 'FAIL'}] {message[:60]!r}  -> {got}  ({elapsed:.1f}s)")
            if not ok:
                print(f"         expected {expected} and text containing {must_contain!r}")
                print(f"         path: {' -> '.join(t['step'] for t in reply.trace)}")
                print(f"         reply: {reply.text[:300]!r}")
                if reply.error:
                    print(f"         error: {reply.error}")
        print()
    db.unlink(missing_ok=True)
    print(f"Result: {passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
