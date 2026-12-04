"""A deterministic stand-in for a real chat model, so the graph can be tested offline.

It mimics function calling: when tools are bound it returns ``tool_calls`` chosen by simple
keyword rules; otherwise it returns a short text answer that echoes the tool result it was given.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult


def _call(name: str, **args: Any) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": uuid.uuid4().hex, "type": "tool_call"}])


class ScriptedChatModel(BaseChatModel):
    tools_bound: bool = False
    fail: bool = False
    transient_failures: list = []  # error messages to raise (once each) before answering, e.g. "429 ..."
    forced_calls: list = []  # tool calls to return (in order) before falling back to the keyword rules

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):  # noqa: D401 - LangChain API
        return self.model_copy(update={"tools_bound": True, "forced_calls": self.forced_calls,
                                        "transient_failures": self.transient_failures})

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        if self.fail:
            raise ConnectionError("simulated LLM outage")
        if self.transient_failures:
            raise RuntimeError(self.transient_failures.pop(0))
        message = self._route(messages) if self.tools_bound else self._answer(messages)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _route(self, messages: list[BaseMessage]) -> AIMessage:
        if self.forced_calls:
            name, args = self.forced_calls.pop(0)
            return _call(name, **args)
        text = next(m.content for m in reversed(messages) if isinstance(m, HumanMessage)).lower()
        previous_ai = next((m.content for m in reversed(messages) if isinstance(m, AIMessage)), "").lower()
        if "raise" in text and "ticket" in text:
            category = "VPN" if "vpn" in text else "Hardware" if "laptop" in text else "Other"
            return _call("create_ticket", category=category, subject=f"{category} not working",
                         description=text, priority="Medium")
        if "ticket" in text and re.search(r"tck-?\d{5}", text):
            return _call("lookup_tickets", ticket_id=re.search(r"tck-?\d{5}", text).group(0))
        if "status of my" in text or "my tickets" in text:
            return _call("lookup_tickets")
        if "down" in text or "outage" in text:
            return _call("check_system_status", service="VPN")
        if text.startswith("how") or "reset" in text:
            return _call("search_knowledge_base", query=text)
        if "i have a vpn issue" in text:
            return AIMessage(content="Sorry to hear that. Could you share your employee ID so I can check your tickets?")
        if text.strip() in {"yes", "yes please"} and "existing tickets" in previous_ai:
            return _call("lookup_tickets")
        return AIMessage(content="I can help with IT support questions, tickets and system status.")

    @staticmethod
    def _answer(messages: list[BaseMessage]) -> AIMessage:
        system = next(m.content for m in messages if isinstance(m, SystemMessage))
        payload = json.loads(system.split("Tool result (JSON):", 1)[1])
        ids = [t["ticket_id"] for t in payload.get("tickets", [])]
        ids += [a["article_id"] for a in payload.get("articles", [])]
        if "employee" in payload:
            ids.append(payload["employee"]["name"])
            return AIMessage(content=f"GROUNDED: found {', '.join(ids)}. Would you like me to check your existing tickets?")
        return AIMessage(content=f"GROUNDED: {', '.join(ids) or payload.get('status')}")
