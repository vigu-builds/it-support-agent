"""LangChain tools the agent can call.

Every tool:
  * has a typed signature + docstring (this becomes the function-calling schema the LLM sees),
  * only reads/writes local data through the repositories in ``data_store``,
  * never raises - it returns a dict with a ``status`` field so the graph can route on it.

Status values: success | not_found | needs_info | duplicate | access_denied | error
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from langchain_core.tools import BaseTool, tool
from pydantic import ValidationError

from .config import Settings
from .data_store import DataSourceError, EmployeeDirectory, SystemStatusService, TicketRepository
from .knowledge_base import KnowledgeBase
from .models import TicketCategory, TicketCreateRequest, TicketPriority, normalise_employee_id, normalise_ticket_id

logger = logging.getLogger("it_support_agent.tools")


@dataclass
class Services:
    """Container for the local data sources (dependency injection for tools and tests)."""

    settings: Settings
    employees: EmployeeDirectory
    tickets: TicketRepository
    knowledge_base: KnowledgeBase
    system_status: SystemStatusService


def build_services(settings: Settings) -> Services:
    return Services(
        settings=settings,
        employees=EmployeeDirectory(settings.employees_file),
        tickets=TicketRepository(settings.database_path, seed_file=settings.seed_tickets_file),
        knowledge_base=KnowledgeBase(settings.knowledge_base_dir, min_score=settings.kb_min_score),
        system_status=SystemStatusService(settings.system_status_file),
    )


def _error(exc: Exception) -> dict:
    logger.exception("Tool failure")
    return {"status": "error", "message": f"A local data source failed: {exc}"}


def build_tools(services: Services) -> dict[str, BaseTool]:
    """Create the tool set bound to the given services. Returns ``{tool_name: tool}``."""

    @tool(parse_docstring=True)
    def search_knowledge_base(query: str) -> dict:
        """Search the IT knowledge base for how-to guides and troubleshooting steps.

        Use for questions like "how do I reset my VPN password" or "Outlook is not syncing".

        Args:
            query: The user's IT question or problem, in plain words.
        """
        try:
            hits = services.knowledge_base.search(query, top_k=services.settings.kb_top_k)
        except DataSourceError as exc:
            return _error(exc)
        if not hits:
            return {"status": "not_found", "message": "No knowledge-base article matches this question."}
        return {"status": "success", "articles": [h.model_dump() for h in hits]}

    @tool(parse_docstring=True)
    def verify_employee(employee_id: str) -> dict:
        """Look up an employee profile by employee ID (format EMP1234) to verify who the user is.

        Args:
            employee_id: The employee ID given by the user, e.g. EMP1024.
        """
        normalised = normalise_employee_id(employee_id)
        if not normalised:
            return {"status": "needs_info", "missing": ["employee_id"],
                    "message": f"'{employee_id}' is not a valid employee ID. It should look like EMP1234."}
        employee = services.employees.get(normalised)
        if not employee:
            return {"status": "not_found", "message": f"No employee found with ID {normalised}."}
        return {"status": "success", "employee": employee.model_dump()}

    @tool(parse_docstring=True)
    def lookup_tickets(employee_id: Optional[str] = None, ticket_id: Optional[str] = None,
                       open_only: bool = False) -> dict:
        """Look up existing IT support tickets and their status.

        Provide ticket_id to fetch one ticket, or employee_id to list that employee's tickets.

        Args:
            employee_id: Employee ID (EMP1234) whose tickets should be listed.
            ticket_id: A specific ticket ID, e.g. TCK-10003.
            open_only: If true, only return tickets that are still open.
        """
        try:
            if ticket_id:
                normalised_ticket = normalise_ticket_id(ticket_id)
                ticket = services.tickets.get(normalised_ticket) if normalised_ticket else None
                if not ticket:
                    return {"status": "not_found", "message": f"No ticket found with ID {ticket_id}."}
                return {"status": "success", "tickets": [ticket.model_dump()]}
            normalised_emp = normalise_employee_id(employee_id)
            if not normalised_emp:
                return {"status": "needs_info", "missing": ["employee_id"],
                        "message": "An employee ID is required to look up tickets."}
            tickets = services.tickets.list_for_employee(normalised_emp, open_only=open_only)
            if not tickets:
                return {"status": "not_found", "employee_id": normalised_emp,
                        "message": f"No {'open ' if open_only else ''}tickets found for {normalised_emp}."}
            return {"status": "success", "employee_id": normalised_emp, "tickets": [t.model_dump() for t in tickets]}
        except DataSourceError as exc:
            return _error(exc)

    @tool(parse_docstring=True)
    def create_ticket(category: TicketCategory, subject: str, description: str,
                      priority: TicketPriority = "Medium", employee_id: Optional[str] = None) -> dict:
        """Raise a NEW IT support ticket. Only call this when the user asks to raise/log/create a ticket.

        Args:
            category: One of VPN, Email, Hardware, Software, Network, Access, Printer, Security, Other.
            subject: Short one-line summary of the problem (max 120 characters).
            description: What is wrong, in the user's words. Do not invent details.
            priority: Low, Medium or High. Use High only if the user cannot work at all.
            employee_id: Employee ID (EMP1234) of the person raising the ticket, if known.
        """
        # The graph validates and asks for confirmation before calling this tool;
        # the checks are repeated here so the tool is safe even if called directly.
        try:
            request = TicketCreateRequest(employee_id=employee_id or "", category=category, subject=subject,
                                          description=description, priority=priority)
        except ValidationError as exc:
            return {"status": "needs_info", "message": "; ".join(e["msg"] for e in exc.errors())}
        if len(request.description.strip()) < services.settings.min_description_length:
            return {"status": "needs_info", "missing": ["description"],
                    "message": "Please describe the problem in a bit more detail."}
        try:
            if not services.employees.get(request.employee_id):
                return {"status": "not_found", "message": f"No employee found with ID {request.employee_id}."}
            duplicate = services.tickets.find_open_duplicate(request.employee_id, request.category)
            if duplicate:
                return {"status": "duplicate", "ticket": duplicate.model_dump()}
            ticket = services.tickets.create(request)
        except DataSourceError as exc:
            return _error(exc)
        return {"status": "success", "ticket": ticket.model_dump()}

    @tool(parse_docstring=True)
    def check_system_status(service: Optional[str] = None) -> dict:
        """Check the current status of IT services (VPN, Email, SSO, Wi-Fi, HR Portal, Printing, Teams).

        Args:
            service: Optional service name to filter on. Leave empty to get all services.
        """
        try:
            last_updated, services_status = services.system_status.get_status(service)
        except DataSourceError as exc:
            return _error(exc)
        if not services_status:
            return {"status": "not_found", "message": f"No status information for '{service}'."}
        return {"status": "success", "last_updated": last_updated,
                "services": [s.model_dump() for s in services_status]}

    tools = [search_knowledge_base, verify_employee, lookup_tickets, create_ticket, check_system_status]
    return {t.name: t for t in tools}
