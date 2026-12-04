"""Deterministic (template-based) replies.

Used for safety-critical messages (asking for missing info, confirmation, duplicates, errors,
ticket creation) so the wording and the facts are exact and can never be hallucinated.
Also used as a fallback when the LLM is unavailable while writing the final answer.
"""

from __future__ import annotations

from typing import Optional

ACTION_LABELS = {
    "create_ticket": "raise a ticket",
    "lookup_tickets": "look up your tickets",
    "verify_employee": "verify your profile",
}


def _ticket_line(t: dict) -> str:
    line = f"- **{t['ticket_id']}** · {t['category']} · {t['subject']} - status **{t['status']}** (updated {t['updated_at'][:10]})"
    if t.get("resolution_notes"):
        line += f"\n  Notes: {t['resolution_notes']}"
    return line


def render_needs_info(result: dict, tool: str) -> str:
    missing = result.get("missing", [])
    if "employee_id" in missing:
        action = ACTION_LABELS.get(tool, "continue")
        return f"To {action}, I need your **employee ID** (format `EMP1234`). Could you share it?"
    return (f"I need a little more information before I can continue: {result.get('message', '')}\n\n"
            "Could you tell me briefly what is wrong and when it started?")


def render_confirmation(draft: dict, employee: Optional[dict]) -> str:
    who = f"{employee['name']} ({draft['employee_id']})" if employee else draft["employee_id"]
    return (
        "Here is the ticket I am about to raise:\n\n"
        f"- **Raised for:** {who}\n"
        f"- **Category:** {draft['category']}\n"
        f"- **Priority:** {draft['priority']}\n"
        f"- **Subject:** {draft['subject']}\n"
        f"- **Description:** {draft['description']}\n\n"
        "Shall I create it? Reply **yes** to confirm or **no** to cancel."
    )


def render_created(ticket: dict) -> str:
    return (
        f"Your ticket **{ticket['ticket_id']}** has been created.\n\n"
        f"- **Category:** {ticket['category']} · **Priority:** {ticket['priority']} · **Status:** {ticket['status']}\n"
        f"- **Subject:** {ticket['subject']}\n\n"
        "The IT service desk will pick it up shortly. You can ask me for its status at any time."
    )


def render_duplicate(ticket: dict) -> str:
    return (
        f"You already have an open **{ticket['category']}** ticket, so I have **not** created a new one "
        "to avoid a duplicate:\n\n"
        f"{_ticket_line(ticket)}\n\n"
        "If this is a different problem, tell me how it differs and I can help further."
    )


def render_error(result: dict) -> str:
    return (f"Sorry, something went wrong: {result.get('message', 'unknown error')}\n\n"
            "Nothing was changed. Please try again in a moment.")


def render_plain(tool: str, result: dict) -> str:
    """Readable rendering of a successful/not-found tool result without using the LLM."""
    status = result.get("status")
    if status != "success":
        return result.get("message", "I could not find that information.")
    if tool == "search_knowledge_base":
        best = result["articles"][0]
        return f"**From the IT knowledge base - {best['title']}:**\n\n{best['content']}"
    if tool == "lookup_tickets":
        return "**From the ticket system:**\n\n" + "\n".join(_ticket_line(t) for t in result["tickets"])
    if tool == "check_system_status":
        lines = [f"- **{s['service']}:** {s['status']} - {s['details']}" for s in result["services"]]
        return f"**From the IT system status page** (updated {result['last_updated']}):\n\n" + "\n".join(lines)
    if tool == "verify_employee":
        emp = result["employee"]
        return (f"Thanks {emp['name'].split()[0]}, I found your profile ({emp['employee_id']}, {emp['department']}). "
                "Would you like me to check your existing tickets or raise a new one?")
    return str(result)


def sources_footer(result: dict) -> str:
    articles = result.get("articles") or []
    if not articles:
        return ""
    refs = "\n".join(f"- {a['article_id']}: {a['title']}" for a in articles)
    return f"\n\n**Sources:**\n{refs}"
