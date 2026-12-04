"""Pydantic domain models shared by the data layer, tools and UI."""

from __future__ import annotations

import re
from typing import Literal, Optional, get_args

from pydantic import BaseModel, Field, field_validator

TicketCategory = Literal["VPN", "Email", "Hardware", "Software", "Network", "Access", "Printer", "Security", "Other"]
TicketPriority = Literal["Low", "Medium", "High"]
OPEN_STATUSES = ("Open", "In Progress", "Pending Approval")
CATEGORIES = get_args(TicketCategory)
PRIORITIES = get_args(TicketPriority)

EMPLOYEE_ID_PATTERN = re.compile(r"\bEMP\s?-?(\d{4})\b", re.IGNORECASE)
TICKET_ID_PATTERN = re.compile(r"\bTCK\s?-?(\d{5})\b", re.IGNORECASE)


def normalise_employee_id(raw: Optional[str]) -> Optional[str]:
    """Return ``EMPdddd`` for inputs like 'emp1024', 'EMP-1024', 'EMP 1024'; else None."""
    if not raw:
        return None
    match = EMPLOYEE_ID_PATTERN.search(raw.strip())
    return f"EMP{match.group(1)}" if match else None


def normalise_ticket_id(raw: Optional[str]) -> Optional[str]:
    """Return ``TCK-ddddd`` for inputs like 'tck10003' or 'TCK-10003'; else None."""
    if not raw:
        return None
    match = TICKET_ID_PATTERN.search(raw.strip())
    return f"TCK-{match.group(1)}" if match else None


class Employee(BaseModel):
    employee_id: str
    name: str
    email: str
    department: str
    location: str
    device: str
    manager: str


class Ticket(BaseModel):
    ticket_id: str
    employee_id: str
    category: str
    subject: str
    description: str
    priority: str
    status: str
    created_at: str
    updated_at: str
    resolution_notes: str = ""

    @property
    def is_open(self) -> bool:
        return self.status in OPEN_STATUSES


class TicketCreateRequest(BaseModel):
    """Validated input for creating a ticket. Validation errors are surfaced to the user."""

    employee_id: str
    category: TicketCategory
    subject: str = Field(min_length=3, max_length=120)
    description: str
    priority: TicketPriority = "Medium"

    @field_validator("category", mode="before")
    @classmethod
    def _normalise_category(cls, value):
        if isinstance(value, str):
            lookup = {c.lower(): c for c in CATEGORIES}
            return lookup.get(value.strip().lower(), value)
        return value

    @field_validator("priority", mode="before")
    @classmethod
    def _normalise_priority(cls, value):
        if isinstance(value, str):
            lookup = {p.lower(): p for p in PRIORITIES}
            return lookup.get(value.strip().lower(), value)
        return value

    @field_validator("employee_id")
    @classmethod
    def _valid_employee_id(cls, value: str) -> str:
        normalised = normalise_employee_id(value)
        if not normalised:
            raise ValueError("employee_id must look like EMP1234")
        return normalised


class KnowledgeHit(BaseModel):
    article_id: str
    title: str
    category: str
    score: float
    content: str


class ServiceStatus(BaseModel):
    service: str
    status: str
    details: str
    incident_id: Optional[str] = None
