"""Terminal chat for quick testing:  python cli.py   (type 'reset' for a new conversation, 'exit' to quit)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from it_support_agent.agent import SupportAgent  # noqa: E402
from it_support_agent.llm import LLMConfigurationError  # noqa: E402


def main() -> None:
    try:
        agent = SupportAgent()
    except LLMConfigurationError as exc:
        sys.exit(f"Configuration error: {exc}")
    thread_id = agent.new_thread_id()
    print("AcmeCorp IT Support Assistant - type 'reset' to start over, 'exit' to quit.\n")
    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if message.lower() in {"exit", "quit"}:
            break
        if message.lower() == "reset":
            thread_id = agent.new_thread_id()
            print("-- new conversation --\n")
            continue
        reply = agent.chat(thread_id, message)
        path = " -> ".join(t["step"] for t in reply.trace)
        print(f"\n[{path}]\nAssistant: {reply.text}\n")


if __name__ == "__main__":
    main()
