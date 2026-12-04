"""Local data sources: employee directory (JSON), tickets (SQLite), system status (JSON).

Each class is a small repository so the tools never touch files or SQL directly.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional

from .models import OPEN_STATUSES, Employee, ServiceStatus, Ticket, TicketCreateRequest

logger = logging.getLogger("it_support_agent.data_store")


class DataSourceError(RuntimeError):
    """Raised when a local data source cannot be read or written."""


def _load_json(path: Path):
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as exc:
        raise DataSourceError(f"Data file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise DataSourceError(f"Invalid JSON in {path}: {exc}") from exc


class EmployeeDirectory:
    """Read-only employee lookup backed by ``employees.json``."""

    def __init__(self, path: Path):
        records = _load_json(path)
        self._employees = {rec["employee_id"].upper(): Employee(**rec) for rec in records}
        logger.info("Loaded %d employees from %s", len(self._employees), path.name)

    def get(self, employee_id: str) -> Optional[Employee]:
        return self._employees.get(employee_id.upper())


class SystemStatusService:
    """Read-only service health backed by ``system_status.json``."""

    def __init__(self, path: Path):
        self._path = path

    def _load(self) -> tuple[str, list[ServiceStatus]]:
        payload = _load_json(self._path)  # re-read so edits show up without a restart
        return payload.get("last_updated", ""), [ServiceStatus(**s) for s in payload["services"]]

    def get_status(self, service: Optional[str] = None) -> tuple[str, list[ServiceStatus]]:
        last_updated, services = self._load()
        if service:
            wanted = service.strip().lower()
            services = [s for s in services if wanted in s.service.lower() or s.service.lower() in wanted]
        return last_updated, services


class TicketRepository:
    """CRUD for support tickets in a local SQLite database."""

    _SCHEMA = """
    CREATE TABLE IF NOT EXISTS tickets (
        ticket_id        TEXT PRIMARY KEY,
        employee_id      TEXT NOT NULL,
        category         TEXT NOT NULL,
        subject          TEXT NOT NULL,
        description      TEXT NOT NULL,
        priority         TEXT NOT NULL,
        status           TEXT NOT NULL,
        created_at       TEXT NOT NULL,
        updated_at       TEXT NOT NULL,
        resolution_notes TEXT NOT NULL DEFAULT ''
    );
    CREATE INDEX IF NOT EXISTS idx_tickets_employee ON tickets(employee_id);
    """

    def __init__(self, db_path: Path, seed_file: Optional[Path] = None):
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(self._SCHEMA)
            empty = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == 0
        if empty and seed_file is not None:
            self._seed(seed_file)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        try:
            conn = sqlite3.connect(self._db_path)
        except sqlite3.Error as exc:
            raise DataSourceError(f"Cannot open ticket database: {exc}") from exc
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            raise DataSourceError(f"Ticket database error: {exc}") from exc
        finally:
            conn.close()

    def _seed(self, seed_file: Path) -> None:
        records = _load_json(seed_file)
        with self._connect() as conn:
            conn.executemany(
                "INSERT OR IGNORE INTO tickets VALUES (:ticket_id, :employee_id, :category, :subject, "
                ":description, :priority, :status, :created_at, :updated_at, :resolution_notes)",
                records,
            )
        logger.info("Seeded %d tickets into %s", len(records), self._db_path.name)

    # ---------- queries ----------
    def get(self, ticket_id: str) -> Optional[Ticket]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM tickets WHERE ticket_id = ?", (ticket_id.upper(),)).fetchone()
        return Ticket(**dict(row)) if row else None

    def list_for_employee(self, employee_id: str, open_only: bool = False) -> list[Ticket]:
        sql = "SELECT * FROM tickets WHERE employee_id = ?"
        params: list = [employee_id.upper()]
        if open_only:
            sql += f" AND status IN ({','.join('?' * len(OPEN_STATUSES))})"
            params.extend(OPEN_STATUSES)
        sql += " ORDER BY created_at DESC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [Ticket(**dict(r)) for r in rows]

    def find_open_duplicate(self, employee_id: str, category: str) -> Optional[Ticket]:
        """Return an open ticket for the same employee and category, if one exists."""
        for ticket in self.list_for_employee(employee_id, open_only=True):
            if ticket.category.lower() == category.lower():
                return ticket
        return None

    # ---------- commands ----------
    def _next_ticket_id(self, conn: sqlite3.Connection) -> str:
        row = conn.execute("SELECT MAX(CAST(SUBSTR(ticket_id, 5) AS INTEGER)) FROM tickets").fetchone()
        return f"TCK-{(row[0] or 10000) + 1:05d}"

    def create(self, request: TicketCreateRequest) -> Ticket:
        now = datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")  # lock the DB so two sessions cannot get the same ticket ID
            ticket = Ticket(
                ticket_id=self._next_ticket_id(conn),
                employee_id=request.employee_id,
                category=request.category,
                subject=request.subject,
                description=request.description,
                priority=request.priority,
                status="Open",
                created_at=now,
                updated_at=now,
            )
            conn.execute(
                "INSERT INTO tickets VALUES (:ticket_id, :employee_id, :category, :subject, :description, "
                ":priority, :status, :created_at, :updated_at, :resolution_notes)",
                ticket.model_dump(),
            )
        logger.info("Created ticket %s for %s (%s)", ticket.ticket_id, ticket.employee_id, ticket.category)
        return ticket
