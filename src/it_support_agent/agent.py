"""High-level facade used by the Streamlit UI, the CLI and the demo script."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

from .config import Settings, get_settings
from .graph import build_graph
from .llm import get_chat_model
from .logging_config import setup_logging
from .tools import Services, build_services

logger = logging.getLogger("it_support_agent.agent")


@dataclass
class AgentReply:
    text: str
    trace: list[dict] = field(default_factory=list)
    employee: Optional[dict] = None
    pending_action: Optional[dict] = None
    error: Optional[str] = None


class SupportAgent:
    """Owns the compiled graph and exposes a simple ``chat(thread_id, message)`` API."""

    def __init__(self, settings: Optional[Settings] = None, llm: Optional[BaseChatModel] = None,
                 services: Optional[Services] = None):
        self.settings = settings or get_settings()
        setup_logging(self.settings)
        self.services = services or build_services(self.settings)
        self.llm = llm or get_chat_model(self.settings)
        self.graph = build_graph(self.llm, self.services)

    @staticmethod
    def new_thread_id() -> str:
        return uuid.uuid4().hex[:12]

    def chat(self, thread_id: str, message: str) -> AgentReply:
        message = (message or "").strip()
        if not message:
            return AgentReply(text="Please type a question or describe your IT issue.")
        config = {"configurable": {"thread_id": thread_id}}
        logger.info("[%s] user: %s", thread_id, message)
        try:
            state = self.graph.invoke({"messages": [HumanMessage(content=message)]}, config=config)
        except Exception as exc:  # last-resort guard so the UI never crashes
            logger.exception("[%s] graph execution failed", thread_id)
            return AgentReply(text="Sorry, something went wrong while processing your request. Please try again.",
                              error=f"{type(exc).__name__}: {exc}")
        reply = AgentReply(
            text=state["messages"][-1].content,
            trace=state.get("trace", []),
            employee=state.get("employee"),
            pending_action=state.get("pending_action"),
        )
        logger.info("[%s] assistant (%s): %s", thread_id,
                    " -> ".join(t["step"] for t in reply.trace), reply.text[:200].replace("\n", " "))
        return reply

    def mermaid_diagram(self) -> str:
        return self.graph.get_graph().draw_mermaid()
