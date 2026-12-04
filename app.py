"""Streamlit chat UI for the AI IT Support Assistant.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from it_support_agent.agent import SupportAgent  # noqa: E402
from it_support_agent.config import get_settings  # noqa: E402
from it_support_agent.data_store import DataSourceError  # noqa: E402
from it_support_agent.llm import LLMConfigurationError  # noqa: E402

st.set_page_config(page_title="IT Support Assistant", page_icon="🛠️", layout="wide")

EXAMPLES = [
    "How do I reset my VPN password?",
    "I have a VPN issue.",
    "Is the VPN down right now?",
    "What is the status of my laptop issue?",
    "My Outlook is not syncing new emails since yesterday. Please raise a ticket.",
]
STATUS_ICONS = {"success": "✅", "not_found": "🔍", "needs_info": "❓", "awaiting_confirmation": "⏳",
                "duplicate": "♻️", "cancelled": "🚫", "error": "⚠️", "access_denied": "🔒"}


@st.cache_resource(show_spinner="Loading agent...")
def load_agent() -> SupportAgent:
    return SupportAgent()


def reset_conversation() -> None:
    st.session_state.thread_id = SupportAgent.new_thread_id()
    st.session_state.history = []
    st.session_state.employee = None
    st.session_state.pending = None


def render_trace(trace: list[dict]) -> None:
    tool_steps = [t for t in trace if t.get("tool")]
    label = "🔧 Agent actions" + (f" - {', '.join(dict.fromkeys(t['tool'] for t in tool_steps))}" if tool_steps else "")
    with st.expander(label, expanded=False):
        for entry in trace:
            icon = STATUS_ICONS.get(entry.get("status", ""), "•")
            line = f"{icon} **{entry['step']}**"
            if entry.get("decision"):
                line += f" - {entry['decision']}"
            if entry.get("mode"):
                line += f" - reply written by: `{entry['mode']}`"
            if entry.get("status"):
                line += f" - status: `{entry['status']}`"
            st.markdown(line)
            if entry.get("args"):
                st.caption("Arguments")
                st.code(json.dumps(entry["args"], indent=2, ensure_ascii=False), language="json")
            if entry.get("result"):
                st.caption("Tool result")
                st.json(entry["result"], expanded=False)


def main() -> None:
    if "thread_id" not in st.session_state:
        reset_conversation()

    settings = get_settings()
    st.title("🛠️ AcmeCorp IT Support Assistant")
    st.caption("Agentic AI with LangGraph · knowledge search · ticket lookup · ticket creation · system status")

    try:
        agent = load_agent()
    except LLMConfigurationError as exc:
        st.error(f"LLM configuration problem: {exc}")
        st.info("Copy `.env.example` to `.env`, set `LLM_PROVIDER` and the matching API key, then restart.")
        st.stop()
    except DataSourceError as exc:
        st.error(f"Could not load local data: {exc}")
        st.stop()

    with st.sidebar:
        st.subheader("Session")
        st.button("🧹 New conversation", on_click=reset_conversation, use_container_width=True)
        st.caption(f"Thread: `{st.session_state.thread_id}`")
        st.caption(f"Model: `{settings.llm_provider}` / `{settings.active_model}`")

        st.subheader("Agent state")
        employee = st.session_state.employee
        if employee:
            st.success(f"Verified: {employee['name']} ({employee['employee_id']})\n\n"
                       f"{employee['department']} · {employee['location']} · {employee['device']}")
        else:
            st.info("Employee not verified yet")
        pending = st.session_state.pending
        if pending:
            st.warning(f"Pending: `{pending['tool']}` waiting for **{pending['awaiting']}**")

        if employee:
            with st.expander("My tickets (live from SQLite)"):
                try:
                    tickets = agent.services.tickets.list_for_employee(employee["employee_id"])
                    st.dataframe([{"ID": t.ticket_id, "Category": t.category, "Status": t.status,
                                   "Subject": t.subject} for t in tickets], hide_index=True)
                except DataSourceError as exc:
                    st.error(str(exc))

        st.subheader("Try asking")
        for example in EXAMPLES:
            if st.button(example, use_container_width=True, key=f"ex-{example}"):
                st.session_state.queued = example
        st.caption("Sample employee IDs: EMP1001, EMP1024, EMP1042, EMP1058")

    for turn in st.session_state.history:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            if turn.get("error"):
                st.error(f"Technical details: {turn['error']}")
            if turn.get("trace"):
                render_trace(turn["trace"])

    prompt = st.chat_input("Describe your IT issue or ask a question...") or st.session_state.pop("queued", None)
    if not prompt:
        return

    st.session_state.history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            reply = agent.chat(st.session_state.thread_id, prompt)
        st.markdown(reply.text)
        if reply.error:
            st.error(f"Technical details: {reply.error}")
        if reply.trace:
            render_trace(reply.trace)

    st.session_state.history.append({"role": "assistant", "content": reply.text, "trace": reply.trace,
                                     "error": reply.error})
    st.session_state.employee = reply.employee
    st.session_state.pending = reply.pending_action
    st.rerun()


if __name__ == "__main__":
    main()
