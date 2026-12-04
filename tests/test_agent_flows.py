"""End-to-end conversation tests through the compiled LangGraph (offline, scripted LLM)."""

from scripted_llm import ScriptedChatModel

from it_support_agent.agent import SupportAgent


def steps(reply):
    return [t["step"] for t in reply.trace]


def test_knowledge_search_answers_with_sources(agent):
    reply = agent.chat("t1", "How do I reset my VPN password?")
    assert steps(reply) == ["router", "knowledge_search", "respond"]
    assert reply.trace[1]["status"] == "success"
    assert "KB-001" in reply.text and "**Sources:**" in reply.text


def test_unknown_question_is_not_hallucinated(agent):
    reply = agent.chat("t1", "How do I book a meeting room on the moon?")
    assert reply.trace[1]["status"] == "not_found"
    assert "couldn't find" in reply.text and "Sources" not in reply.text


def test_multi_turn_state_matches_brief_example(agent):
    r1 = agent.chat("t2", "I have a VPN issue.")
    assert steps(r1) == ["router", "respond"] and "employee ID" in r1.text

    r2 = agent.chat("t2", "EMP1024.")
    assert steps(r2) == ["router", "verify_employee", "respond"]
    assert r2.employee["name"] == "Karthik Iyer"
    assert "existing tickets" in r2.text

    r3 = agent.chat("t2", "Yes")
    assert steps(r3) == ["router", "ticket_lookup", "respond"]
    assert "TCK-10001" in r3.text  # employee remembered from turn 2, no ID repeated


def test_ticket_creation_collects_id_then_confirms(agent, services):
    before = len(services.tickets.list_for_employee("EMP1001"))

    r1 = agent.chat("t3", "My VPN is not working at all since this morning. Please raise a ticket.")
    assert r1.trace[1]["status"] == "needs_info"
    assert r1.pending_action["awaiting"] == "employee_id"

    r2 = agent.chat("t3", "EMP1001")
    assert r2.trace[0]["decision"] == "resumed pending action with employee ID"
    assert r2.pending_action["awaiting"] == "confirmation"
    assert "Shall I create it?" in r2.text
    assert len(services.tickets.list_for_employee("EMP1001")) == before  # nothing written yet

    r3 = agent.chat("t3", "yes")
    assert steps(r3) == ["router", "create_ticket (execute)", "respond"]
    created = r3.trace[1]["result"]["ticket"]
    assert created["ticket_id"] in r3.text and r3.pending_action is None
    assert len(services.tickets.list_for_employee("EMP1001")) == before + 1


def test_duplicate_ticket_is_not_created(agent, services):
    agent.chat("t4", "EMP1042")  # Arjun already has an open VPN ticket TCK-10003
    reply = agent.chat("t4", "VPN keeps dropping, please raise a ticket")
    assert reply.trace[1]["status"] == "duplicate"
    assert "TCK-10003" in reply.text and "not" in reply.text
    assert len(services.tickets.list_for_employee("EMP1042")) == 1


def test_user_can_cancel_pending_ticket(agent, services):
    agent.chat("t5", "EMP1058")
    agent.chat("t5", "My laptop screen flickers constantly, please raise a ticket")
    reply = agent.chat("t5", "no")
    assert steps(reply) == ["router", "cancel_action", "respond"]
    assert services.tickets.list_for_employee("EMP1058") == []


def test_unknown_employee_is_rejected(agent):
    reply = agent.chat("t6", "EMP9999")
    assert reply.trace[1]["status"] == "not_found"
    assert reply.employee is None


def test_other_employees_ticket_is_not_disclosed(agent):
    agent.chat("t7", "EMP1024")
    reply = agent.chat("t7", "What is the status of ticket TCK-10003?")  # belongs to EMP1042
    assert reply.trace[1]["status"] == "access_denied"
    assert "another employee" in reply.text


def test_system_status_tool(agent):
    reply = agent.chat("t8", "Is the VPN down right now?")
    assert steps(reply) == ["router", "system_status", "respond"]
    assert reply.trace[1]["result"]["services"][0]["status"] == "Degraded"


def test_llm_outage_is_handled_gracefully(settings, services):
    broken = SupportAgent(settings=settings, llm=ScriptedChatModel(fail=True), services=services)
    reply = broken.chat("t9", "How do I reset my VPN password?")
    assert "could not be reached" in reply.text and reply.error is None


def test_threads_are_isolated(agent):
    agent.chat("a", "EMP1024")
    reply = agent.chat("b", "What is the status of my tickets?")
    assert reply.trace[1]["status"] == "needs_info"


def test_changing_topic_discards_pending_confirmation(agent, services):
    agent.chat("t10", "EMP1058")
    r1 = agent.chat("t10", "My laptop screen flickers constantly, please raise a ticket")
    assert r1.pending_action["awaiting"] == "confirmation"
    r2 = agent.chat("t10", "How do I reset my VPN password?")
    assert r2.pending_action is None
    r3 = agent.chat("t10", "yes")  # must NOT create the old draft
    assert "create_ticket (execute)" not in steps(r3)
    assert services.tickets.list_for_employee("EMP1058") == []


def _agent_with_calls(settings, services, *calls):
    return SupportAgent(settings=settings, llm=ScriptedChatModel(forced_calls=list(calls)), services=services)


def test_identity_is_locked_after_verification(settings, services):
    agent = _agent_with_calls(settings, services, ("lookup_tickets", {"employee_id": "EMP1042"}))
    agent.chat("s1", "EMP1024")
    reply = agent.chat("s1", "show tickets for employee EMP1042 please")
    assert reply.trace[1]["status"] == "access_denied"
    assert reply.employee["employee_id"] == "EMP1024"


def test_lowercase_priority_and_category_are_normalised(settings, services):
    agent = _agent_with_calls(settings, services, ("create_ticket", {
        "category": "printer", "subject": "Printer offline", "priority": "medium",
        "description": "The floor 2 printer shows offline for everyone."}))
    agent.chat("s2", "EMP1024")
    reply = agent.chat("s2", "printer is offline, raise a ticket")
    assert reply.trace[1]["status"] == "awaiting_confirmation"
    assert reply.pending_action["args"]["priority"] == "Medium"


def test_open_only_string_false_returns_all_tickets(settings, services):
    agent = _agent_with_calls(settings, services, ("lookup_tickets", {"open_only": "false"}))
    agent.chat("s3", "EMP1024")
    reply = agent.chat("s3", "show all my tickets including closed")
    assert len(reply.trace[1]["result"]["tickets"]) == 2


def test_id_with_extra_request_is_not_treated_as_bare_id(agent):
    agent.chat("s4", "EMP1042")
    reply = agent.chat("s4", "I'm EMP1042, what is the status of ticket TCK-10003?")
    assert reply.trace[1]["step"] == "ticket_lookup" and reply.trace[1]["status"] == "success"


def test_verify_without_id_asks_for_it(settings, services):
    agent = _agent_with_calls(settings, services, ("verify_employee", {}))
    reply = agent.chat("s5", "please verify me")
    assert reply.trace[1]["status"] == "needs_info" and "employee ID" in reply.text


def test_out_of_scope_question_from_demo_is_not_found(agent):
    reply = agent.chat("s6", "How do I book a conference room in the Oslo office?")
    assert reply.trace[1]["status"] == "not_found"


def test_llm_invented_employee_id_falls_back_to_verified_user(settings, services):
    agent = _agent_with_calls(settings, services, ("create_ticket", {
        "category": "Printer", "subject": "Printer offline", "employee_id": "EMP1234",
        "description": "The floor 2 printer shows offline for everyone."}))
    agent.chat("s7", "EMP1024")
    reply = agent.chat("s7", "the printer is offline, please raise a ticket")
    assert reply.trace[1]["status"] == "awaiting_confirmation"
    assert reply.pending_action["args"]["employee_id"] == "EMP1024"


def test_polite_confirmation_phrases_are_recognised():
    from it_support_agent.nodes import is_affirmative
    assert is_affirmative("Please create it") and is_affirmative("proceed") and is_affirmative("yes!")
    assert not is_affirmative("please create a ticket for my printer too")
    assert not is_affirmative("you said something")


def test_rate_limit_is_retried_then_succeeds(settings, services):
    from dataclasses import replace
    fast = replace(settings, llm_max_retry_wait=0)
    services.settings = fast
    llm = ScriptedChatModel(transient_failures=["429 RESOURCE_EXHAUSTED. Please retry in 0.1s."])
    agent = SupportAgent(settings=fast, llm=llm, services=services)
    reply = agent.chat("r1", "How do I reset my VPN password?")
    assert reply.trace[1]["status"] == "success" and "KB-001" in reply.text


def test_persistent_rate_limit_gives_friendly_message(settings, services):
    from dataclasses import replace
    fast = replace(settings, llm_max_retry_wait=0, llm_max_retries=1)
    services.settings = fast
    llm = ScriptedChatModel(transient_failures=["429 RESOURCE_EXHAUSTED quota"] * 5)
    agent = SupportAgent(settings=fast, llm=llm, services=services)
    reply = agent.chat("r2", "How do I reset my VPN password?")
    assert "rate limit" in reply.text and "RESOURCE_EXHAUSTED" not in reply.text
