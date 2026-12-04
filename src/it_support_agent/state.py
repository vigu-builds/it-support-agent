"""LangGraph state schema.

Long-lived keys (kept across turns by the checkpointer, per conversation thread):
    messages, employee, pending_action
Per-turn keys (reset by the router at the start of every turn):
    route, tool_call, tool_result, direct_reply, trace
"""

from __future__ import annotations

from typing import Annotated, Any, Optional, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class PendingAction(TypedDict):
    """An action the agent started but cannot finish until the user supplies something."""

    tool: str                 # "create_ticket" | "lookup_tickets"
    args: dict[str, Any]      # arguments collected so far
    awaiting: str             # "employee_id" | "confirmation" | "details"


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    employee: Optional[dict]            # verified employee profile
    pending_action: Optional[PendingAction]

    route: str                          # name of the next node chosen by the router
    tool_call: Optional[dict]           # {"name": str, "args": dict} chosen by the LLM
    tool_result: Optional[dict]         # output of the executed tool (always has "status")
    direct_reply: Optional[str]         # LLM answer when no tool was needed
    trace: list[dict]                   # actions taken this turn, shown in the UI
