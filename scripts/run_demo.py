"""Run scripted demo conversations against the configured LLM and save the transcript.

    python scripts/run_demo.py            # writes samples/sample_output.md

Uses a fresh copy of the ticket database (data/demo_tickets.db) so your main DB is untouched.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from it_support_agent.agent import SupportAgent  # noqa: E402
from it_support_agent.config import get_settings  # noqa: E402

SCENARIOS = json.loads((ROOT / "samples" / "sample_inputs.json").read_text(encoding="utf-8"))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles
    settings = get_settings()
    demo_db = settings.data_dir / "demo_tickets.db"
    demo_db.unlink(missing_ok=True)
    agent = SupportAgent(settings=replace(settings, database_path=demo_db))

    lines = [f"# Sample output - {datetime.now():%Y-%m-%d %H:%M}",
             f"Model: `{settings.llm_provider}` / `{settings.active_model}`", ""]
    for scenario in SCENARIOS:
        thread_id = agent.new_thread_id()
        lines += [f"## {scenario['title']}", f"_{scenario['demonstrates']}_", ""]
        for message in scenario["turns"]:
            reply = agent.chat(thread_id, message)
            path = " → ".join(t["step"] for t in reply.trace)
            tools = [f"{t['tool']}({json.dumps(t.get('args', {}), ensure_ascii=False)}) → {t.get('status')}"
                     for t in reply.trace if t.get("tool")]
            lines += [f"**User:** {message}", "", f"`graph path: {path}`"]
            lines += [f"`tool: {t}`" for t in tools]
            lines += ["", "**Assistant:**", "", reply.text, "", "---", ""]
            print(f"> {message}\n[{path}]\n{reply.text}\n")

    out = ROOT / "samples" / "sample_output.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Transcript written to {out}")


if __name__ == "__main__":
    main()
