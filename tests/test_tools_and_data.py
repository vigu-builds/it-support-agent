"""Unit tests for the data layer and the LangChain tools."""

from it_support_agent.models import normalise_employee_id, normalise_ticket_id
from it_support_agent.tools import build_tools


def test_id_normalisation():
    assert normalise_employee_id("emp-1024") == "EMP1024"
    assert normalise_employee_id("my id is EMP 1024") == "EMP1024"
    assert normalise_employee_id("12345") is None
    assert normalise_ticket_id("tck10003") == "TCK-10003"


def test_kb_search_ranks_relevant_article_first(services):
    hits = services.knowledge_base.search("outlook not syncing on my phone")
    assert hits[0].article_id == "KB-003"


def test_create_ticket_tool_validates_and_generates_id(services):
    tools = build_tools(services)
    bad = tools["create_ticket"].invoke({"category": "VPN", "subject": "VPN", "description": "broken",
                                         "employee_id": "EMP1024"})
    assert bad["status"] == "needs_info"  # description too short

    ok = tools["create_ticket"].invoke({"category": "Printer", "subject": "Printer offline",
                                        "description": "The floor 2 printer shows offline for everyone.",
                                        "employee_id": "EMP1024"})
    assert ok["status"] == "success" and ok["ticket"]["ticket_id"] == "TCK-10007"
    assert services.tickets.get("TCK-10007").status == "Open"


def test_create_ticket_tool_blocks_duplicates(services):
    tools = build_tools(services)
    result = tools["create_ticket"].invoke({"category": "Hardware", "subject": "Battery issue",
                                            "description": "Battery still drains very fast.",
                                            "employee_id": "EMP1024"})
    assert result["status"] == "duplicate" and result["ticket"]["ticket_id"] == "TCK-10001"


def test_lookup_tool_handles_missing_ticket(services):
    result = build_tools(services)["lookup_tickets"].invoke({"ticket_id": "TCK-99999"})
    assert result["status"] == "not_found"


def test_tool_reports_data_source_failure(services, settings):
    settings.system_status_file.unlink()
    result = build_tools(services)["check_system_status"].invoke({})
    assert result["status"] == "error"
