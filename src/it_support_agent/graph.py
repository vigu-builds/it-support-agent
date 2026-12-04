"""Builds the LangGraph StateGraph: nodes, edges and conditional routing."""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from .nodes import ROUTES, AgentNodes
from .state import AgentState
from .tools import Services, build_tools


def select_route(state: AgentState) -> str:
    """Conditional edge: go to whichever node the router picked."""
    route = state.get("route", "respond")
    return route if route in ROUTES else "respond"


def build_graph(llm: BaseChatModel, services: Services, checkpointer: BaseCheckpointSaver | None = None):
    nodes = AgentNodes(llm, build_tools(services), services)
    graph = StateGraph(AgentState)

    graph.add_node("route_request", nodes.route_request)
    graph.add_node("knowledge_search", nodes.knowledge_search)
    graph.add_node("system_status", nodes.system_status)
    graph.add_node("verify_employee", nodes.verify_employee)
    graph.add_node("ticket_lookup", nodes.ticket_lookup)
    graph.add_node("create_ticket", nodes.create_ticket)
    graph.add_node("confirm_ticket", nodes.confirm_ticket)
    graph.add_node("cancel_action", nodes.cancel_action)
    graph.add_node("respond", nodes.respond)

    graph.add_edge(START, "route_request")
    graph.add_conditional_edges("route_request", select_route, {route: route for route in ROUTES})
    for node in ROUTES:
        if node != "respond":
            graph.add_edge(node, "respond")
    graph.add_edge("respond", END)

    # The checkpointer stores state per thread_id -> conversation memory across turns.
    return graph.compile(checkpointer=checkpointer or InMemorySaver())
