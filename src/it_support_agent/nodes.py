"""LangGraph node implementations.

Flow per user turn:
    route_request  ->  one tool node (or straight to respond)  ->  respond  ->  END

* ``route_request`` is the intent/decision node. It first resolves pending multi-turn actions
  deterministically (e.g. the user answering "yes" or giving an employee ID), otherwise asks the LLM,
  which is bound to the tools (function calling), to pick a tool and its arguments.
* Tool nodes validate inputs, enrich them from state (verified employee), call the LangChain tool,
  and record what happened in ``trace`` for the UI.
* ``respond`` writes the final answer - grounded by the LLM for informational results, templated for
  safety-critical ones (confirmation, duplicates, errors, created tickets).
"""

from __future__ import annotations

import logging
import re
from typing import Any, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from pydantic import ValidationError

from . import responses
from .data_store import DataSourceError
from .llm_retry import friendly_llm_error, invoke_with_retry
from .models import TicketCreateRequest, normalise_employee_id, normalise_ticket_id
from .prompts import build_response_prompt, build_router_prompt
from .state import AgentState
from .tools import Services

logger = logging.getLogger("it_support_agent.nodes")

TOOL_TO_NODE = {
    "search_knowledge_base": "knowledge_search",
    "check_system_status": "system_status",
    "verify_employee": "verify_employee",
    "lookup_tickets": "ticket_lookup",
    "create_ticket": "create_ticket",
}
ROUTES = (*TOOL_TO_NODE.values(), "confirm_ticket", "cancel_action", "respond")

HISTORY_WINDOW = 10
_AFFIRMATIVE = re.compile(r"^\s*(yes|y|yeah|yep|sure|ok|okay|confirm|confirmed|go ahead|please do|do it|correct|"
                          r"proceed|submit it|create it|raise it|please (create|raise|submit|proceed)( it)?\s*[.!]*\s*$)\b",
                          re.IGNORECASE)
_NEGATIVE = re.compile(r"^\s*(no|n|nope|cancel|don't|do not|stop|never mind|nevermind)\b", re.IGNORECASE)

_LLM_WRITTEN_TOOLS = {"search_knowledge_base", "lookup_tickets", "check_system_status", "verify_employee"}


def is_affirmative(text: str) -> bool:
    return bool(_AFFIRMATIVE.match(text))


def is_negative(text: str) -> bool:
    return bool(_NEGATIVE.match(text))


def _is_bare_id_message(text: str) -> bool:
    """True for short replies like 'EMP1024', 'EMP1024.' or 'I'm EMP1024' (no other request in it)."""
    if normalise_ticket_id(text):
        return False
    remainder = re.sub(r"EMP\s?-?\d{4}", "", text, flags=re.IGNORECASE)
    remainder = re.sub(r"\b(my|id|is|it's|its|i'm|im|i am|employee|here|this|sure|ok)\b|[^\w\s]", " ",
                       remainder, flags=re.IGNORECASE)
    return not remainder.split()


def _as_bool(value: Any) -> bool:
    """LLMs sometimes send booleans as strings ('false'); parse them safely."""
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def _identity_conflict(known: dict, requested_id: str) -> dict:
    return {"status": "access_denied", "tool": "verify_employee",
            "message": (f"You are verified as {known['name']} ({known['employee_id']}) in this conversation, "
                        f"so I can't act for {requested_id}. Start a new conversation to switch employee.")}


def _content_text(content: Any) -> str:
    """Normalise LLM message content (str or list of parts, e.g. from Gemini) to text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content)


class AgentNodes:
    def __init__(self, llm: BaseChatModel, tools: dict[str, BaseTool], services: Services):
        self.llm = llm
        self.router_llm = llm.bind_tools(list(tools.values()))
        self.tools = tools
        self.services = services

    # ------------------------------------------------------------------ helpers
    def _invoke(self, model, messages):
        settings = self.services.settings
        return invoke_with_retry(lambda: model.invoke(messages), settings.llm_max_retries, settings.llm_max_retry_wait)

    @staticmethod
    def _last_user_text(state: AgentState) -> str:
        for message in reversed(state.get("messages", [])):
            if isinstance(message, HumanMessage):
                return _content_text(message.content)
        return ""

    @staticmethod
    def _history(state: AgentState) -> list[BaseMessage]:
        return list(state.get("messages", []))[-HISTORY_WINDOW:]

    @staticmethod
    def _trace(state: AgentState, **entry: Any) -> list[dict]:
        return [*state.get("trace", []), entry]

    def _run_tool(self, name: str, args: dict) -> dict:
        logger.info("Calling tool %s with %s", name, args)
        try:
            result = self.tools[name].invoke(args)
        except Exception as exc:  # tool schema errors, unexpected failures
            logger.exception("Tool %s failed", name)
            result = {"status": "error", "message": f"The {name} tool failed: {exc}"}
        result.setdefault("tool", name)
        return result

    def _resolve_employee(self, state: AgentState, employee_id: Optional[str]) -> tuple[Optional[dict], Optional[dict]]:
        """Return (employee, error_result). Re-uses the verified employee from state when IDs match."""
        known = state.get("employee")
        emp_id = normalise_employee_id(employee_id)
        if known and emp_id and emp_id != known["employee_id"] and emp_id != normalise_employee_id(
                self._last_user_text(state)):
            # The model filled in an ID the user never typed this turn - trust the verified identity instead.
            logger.warning("Ignoring LLM-supplied employee_id %s; using verified %s", emp_id, known["employee_id"])
            emp_id = None
        emp_id = emp_id or (known["employee_id"] if known else None)
        if not emp_id:
            return None, None
        if known and known["employee_id"] == emp_id:
            return known, None
        if known:  # identity is locked once verified - prevents reading/acting for other employees
            return None, _identity_conflict(known, emp_id)
        result = self._run_tool("verify_employee", {"employee_id": emp_id})
        if result["status"] != "success":
            return None, result
        return result["employee"], None

    # ------------------------------------------------------------------ router
    def route_request(self, state: AgentState) -> dict:
        text = self._last_user_text(state)
        reset: dict[str, Any] = {"tool_call": None, "tool_result": None, "direct_reply": None, "trace": []}
        pending = state.get("pending_action")
        emp_in_message = normalise_employee_id(text)

        # 1) Deterministic handling of multi-turn follow-ups.
        if pending:
            if pending["awaiting"] == "confirmation" and is_affirmative(text):
                return {**reset, "route": "confirm_ticket",
                        "trace": [{"step": "router", "decision": "user confirmed the pending ticket"}]}
            if pending["awaiting"] == "confirmation" and is_negative(text):
                return {**reset, "route": "cancel_action",
                        "trace": [{"step": "router", "decision": "user cancelled the pending action"}]}
            if pending["awaiting"] == "employee_id" and emp_in_message:
                call = {"name": pending["tool"], "args": {**pending["args"], "employee_id": emp_in_message}}
                return {**reset, "route": TOOL_TO_NODE[pending["tool"]], "tool_call": call,
                        "trace": [{"step": "router", "decision": "resumed pending action with employee ID",
                                   "tool": call["name"], "args": call["args"]}]}

        known = state.get("employee")
        if emp_in_message and _is_bare_id_message(text) and not (known and known["employee_id"] == emp_in_message):
            call = {"name": "verify_employee", "args": {"employee_id": emp_in_message}}
            return {**reset, "route": "verify_employee", "tool_call": call,
                    "trace": [{"step": "router", "decision": "employee ID detected", "tool": call["name"],
                               "args": call["args"]}]}

        # 2) LLM decides (function calling).
        prompt = build_router_prompt(known, pending)
        try:
            messages = [SystemMessage(content=prompt), *self._history(state)]
            ai: AIMessage = self._invoke(self.router_llm, messages)
        except Exception as exc:
            logger.error("Router LLM call failed: %s", str(exc).splitlines()[0][:300])
            return {**reset, "route": "respond",
                    "tool_result": {"status": "error", "tool": "llm",
                                    "message": friendly_llm_error(exc)},
                    "trace": [{"step": "router", "decision": "LLM error", "error": str(exc)}]}

        if ai.tool_calls:
            call = ai.tool_calls[0]
            if call["name"] not in TOOL_TO_NODE:
                return {**reset, "route": "respond",
                        "tool_result": {"status": "error", "tool": "llm",
                                        "message": f"the model requested an unknown tool '{call['name']}'"}}
            if len(ai.tool_calls) > 1:
                logger.info("LLM requested %d tools; executing the first only", len(ai.tool_calls))
            tool_call = {"name": call["name"], "args": dict(call.get("args") or {})}
            update = {**reset, "route": TOOL_TO_NODE[call["name"]], "tool_call": tool_call,
                      "trace": [{"step": "router", "decision": "LLM selected a tool", "tool": tool_call["name"],
                                 "args": tool_call["args"]}]}
            if pending and pending["tool"] != tool_call["name"]:
                # The user moved on; drop the stale draft so a later "yes" cannot trigger it by accident.
                update["pending_action"] = None
                update["trace"][0]["note"] = f"discarded pending {pending['tool']}"
            return update

        return {**reset, "route": "respond", "direct_reply": _content_text(ai.content),
                "trace": [{"step": "router", "decision": "no tool needed - direct answer"}]}

    # ------------------------------------------------------------------ tool nodes
    def knowledge_search(self, state: AgentState) -> dict:
        args = dict(state["tool_call"]["args"])
        args["query"] = args.get("query") or self._last_user_text(state)
        result = self._run_tool("search_knowledge_base", args)
        return {"tool_result": result,
                "trace": self._trace(state, step="knowledge_search", tool="search_knowledge_base", args=args,
                                     status=result["status"], result=result)}

    def system_status(self, state: AgentState) -> dict:
        args = {k: v for k, v in state["tool_call"]["args"].items() if v}
        result = self._run_tool("check_system_status", args)
        return {"tool_result": result,
                "trace": self._trace(state, step="system_status", tool="check_system_status", args=args,
                                     status=result["status"], result=result)}

    def verify_employee(self, state: AgentState) -> dict:
        args = dict(state["tool_call"]["args"])
        emp_id = normalise_employee_id(args.get("employee_id")) or normalise_employee_id(self._last_user_text(state))
        known = state.get("employee")
        if not emp_id:
            result = {"status": "needs_info", "tool": "verify_employee", "missing": ["employee_id"]}
        elif known and known["employee_id"] != emp_id:
            result = _identity_conflict(known, emp_id)
        else:
            args["employee_id"] = emp_id
            result = self._run_tool("verify_employee", args)
        update: dict[str, Any] = {"tool_result": result}
        if result["status"] == "success":
            update["employee"] = result["employee"]
        update["trace"] = self._trace(state, step="verify_employee", tool="verify_employee", args=args,
                                      status=result["status"], result=result)
        return update

    def ticket_lookup(self, state: AgentState) -> dict:
        args = dict(state["tool_call"]["args"])
        update: dict[str, Any] = {}
        employee, error = self._resolve_employee(state, args.get("employee_id"))
        if error:
            result = error
        elif not employee:
            result = {"status": "needs_info", "tool": "lookup_tickets", "missing": ["employee_id"],
                      "message": "Employee ID required to look up tickets."}
            update["pending_action"] = {"tool": "lookup_tickets", "args": args, "awaiting": "employee_id"}
        else:
            update["employee"] = employee
            update["pending_action"] = None
            ticket_id = normalise_ticket_id(args.get("ticket_id"))
            if ticket_id:
                result = self._run_tool("lookup_tickets", {"ticket_id": ticket_id})
                tickets = result.get("tickets") or []
                if tickets and tickets[0]["employee_id"] != employee["employee_id"]:
                    result = {"status": "access_denied", "tool": "lookup_tickets",
                              "message": f"Ticket {ticket_id} belongs to another employee, so I can't share it."}
            else:
                result = self._run_tool("lookup_tickets", {"employee_id": employee["employee_id"],
                                                           "open_only": _as_bool(args.get("open_only", False))})
        update["tool_result"] = result
        update["trace"] = self._trace(state, step="ticket_lookup", tool="lookup_tickets", args=args,
                                      status=result["status"], result=result)
        return update

    def create_ticket(self, state: AgentState) -> dict:
        """Validate a ticket request and ask for confirmation. Nothing is written here."""
        args = {k: v for k, v in state["tool_call"]["args"].items() if v not in (None, "")}
        pending = state.get("pending_action")
        if pending and pending["tool"] == "create_ticket":
            args = {**pending["args"], **args}  # keep details collected in earlier turns
        update: dict[str, Any] = {}

        employee, error = self._resolve_employee(state, args.get("employee_id"))
        if error:
            result = {**error, "tool": "create_ticket"}
            update["pending_action"] = {"tool": "create_ticket", "args": args, "awaiting": "employee_id"}
        elif not employee:
            result = {"status": "needs_info", "tool": "create_ticket", "missing": ["employee_id"]}
            update["pending_action"] = {"tool": "create_ticket", "args": args, "awaiting": "employee_id"}
        else:
            update["employee"] = employee
            args["employee_id"] = employee["employee_id"]
            result, update["pending_action"] = self._validate_ticket(args)

        update["tool_result"] = result
        update["trace"] = self._trace(state, step="create_ticket (validate)", tool="create_ticket", args=args,
                                      status=result["status"], result=result)
        return update

    def _validate_ticket(self, args: dict) -> tuple[dict, Optional[dict]]:
        try:
            request = TicketCreateRequest(**args)
        except ValidationError as exc:
            fields = sorted({str(e["loc"][0]) for e in exc.errors() if e["loc"]})
            # Drop invalid values so the next attempt is not stuck with them.
            kept = {k: v for k, v in args.items() if k not in fields}
            return ({"status": "needs_info", "tool": "create_ticket", "missing": fields,
                     "message": f"missing or invalid: {', '.join(fields)}"},
                    {"tool": "create_ticket", "args": kept, "awaiting": "details"})
        if len(request.description.strip()) < self.services.settings.min_description_length:
            return ({"status": "needs_info", "tool": "create_ticket", "missing": ["description"],
                     "message": "the description is too short"},
                    {"tool": "create_ticket", "args": args, "awaiting": "details"})
        try:
            duplicate = self.services.tickets.find_open_duplicate(request.employee_id, request.category)
        except DataSourceError as exc:
            return {"status": "error", "tool": "create_ticket", "message": str(exc)}, None
        if duplicate:
            return {"status": "duplicate", "tool": "create_ticket", "ticket": duplicate.model_dump()}, None
        draft = request.model_dump()
        return ({"status": "awaiting_confirmation", "tool": "create_ticket", "draft": draft},
                {"tool": "create_ticket", "args": draft, "awaiting": "confirmation"})

    def confirm_ticket(self, state: AgentState) -> dict:
        pending = state["pending_action"]
        result = self._run_tool("create_ticket", pending["args"])
        return {"tool_result": result, "pending_action": None,
                "trace": self._trace(state, step="create_ticket (execute)", tool="create_ticket",
                                     args=pending["args"], status=result["status"], result=result)}

    def cancel_action(self, state: AgentState) -> dict:
        pending = state.get("pending_action") or {}
        return {"tool_result": {"status": "cancelled", "tool": pending.get("tool", "")}, "pending_action": None,
                "trace": self._trace(state, step="cancel_action", status="cancelled")}

    # ------------------------------------------------------------------ final answer
    def respond(self, state: AgentState) -> dict:
        result = state.get("tool_result")
        employee = state.get("employee")
        mode = "template"

        if state.get("direct_reply") and not result:
            text, mode = state["direct_reply"], "llm-direct"
        elif not result:
            text = "Sorry, I didn't understand that. Could you rephrase your IT question?"
        else:
            tool, status = result.get("tool", ""), result.get("status")
            if status == "needs_info":
                text = responses.render_needs_info(result, tool)
            elif status == "awaiting_confirmation":
                text = responses.render_confirmation(result["draft"], employee)
            elif status == "duplicate":
                text = responses.render_duplicate(result["ticket"])
            elif status == "cancelled":
                text = "Okay, I have cancelled that. No ticket was created."
            elif status == "error":
                text = responses.render_error(result)
            elif status == "access_denied":
                text = result["message"]
            elif tool == "create_ticket" and status == "success":
                text = responses.render_created(result["ticket"])
            elif tool == "search_knowledge_base" and status == "not_found":
                text = ("I couldn't find an answer to that in the IT knowledge base, and I don't want to guess. "
                        "Would you like me to raise a support ticket so a technician can help?")
            elif tool in _LLM_WRITTEN_TOOLS and status == "success":
                text, mode = self._grounded_answer(tool, result, employee, state)
            else:
                text = responses.render_plain(tool, result)
            if tool == "search_knowledge_base" and status == "success":
                text += responses.sources_footer(result)

        return {"messages": [AIMessage(content=text)],
                "trace": self._trace(state, step="respond", mode=mode)}

    def _grounded_answer(self, tool: str, result: dict, employee: Optional[dict], state: AgentState) -> tuple[str, str]:
        prompt = build_response_prompt(tool, result, employee)
        try:
            ai = self._invoke(self.llm, [SystemMessage(content=prompt), *self._history(state)])
            text = _content_text(ai.content).strip()
            if text:
                return text, "llm-grounded"
        except Exception as exc:
            logger.error("Response LLM call failed, using template fallback: %s", str(exc).splitlines()[0][:300])
        return responses.render_plain(tool, result), "template-fallback"
