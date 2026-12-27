from __future__ import annotations

from datetime import date, timedelta

import pytest

from shopassist import policy
from shopassist.db import CUSTOMERS, ORDERS, Store
from shopassist.memory import LongTermMemory
from shopassist.tools import TicketContext, ToolBox

TODAY = date(2026, 12, 15)


@pytest.fixture
def store():
    s = Store()
    s.seed(TODAY)
    return s


def box(store, sender, ticket="T-1"):
    return ToolBox(TicketContext(ticket, sender, store, TODAY))


# ------------------------------------------------------------------------------------------------ the data and the memory


def test_the_demo_data_is_relative_to_today_so_it_behaves_the_same_every_day(store):
    other = Store()
    other.seed(date(2027, 3, 1))
    a, b = store.order("ORD-1001"), other.order("ORD-1001")
    assert a["delivered_on"] == (TODAY - timedelta(days=5)).isoformat() and b["delivered_on"] == (date(2027, 3, 1) - timedelta(days=5)).isoformat()
    assert len(store.customers()) == len(CUSTOMERS) == 10 and store.order("ord-1002")["tracking"] == "TRK-558201"
    assert store.order("ORD-9999") is None and store.customer("AMIRA.HASSAN@example.com")["name"] == "Amira Hassan"
    assert {o[0] for o in ORDERS} == {f"ORD-{n}" for n in range(1001, 1011)}


def test_seeding_again_replaces_everything(store):
    store.add_refund("ORD-1001", 5.0, "damaged", TODAY, "T-9")
    store.seed(TODAY)
    assert store.refunds() == [] and store.order("ORD-1001")["refunded"] == 0


def test_long_term_memory_counts_problem_contacts_in_the_last_30_days(store):
    memory = LongTermMemory(store, TODAY)
    assert memory.problem_contacts("hana.ibrahim@example.com") == 2 and memory.problem_contacts("omar.khalil@example.com") == 0
    store.add_interaction("omar.khalil@example.com", "T-1", TODAY, "complaint", None, "reply", "x")
    assert memory.problem_contacts("omar.khalil@example.com") == 1
    assert memory.problem_contacts("hana.ibrahim@example.com", days=10) == 1  # only the contact 9 days ago
    assert len(memory.recall("hana.ibrahim@example.com")) == 2 and memory.recall("omar.khalil@example.com", days=30)[0]["intent"] == "complaint"
    assert "(9 days ago) damaged_or_wrong_item ORD-0950 -> refund" in memory.describe("hana.ibrahim@example.com")[0]


def test_the_customer_record_is_the_memory_the_agent_reads_first(store):
    text = box(store, "hana.ibrahim@example.com").customer_record().text
    assert "Hana Ibrahim" in text and "ORD-1008 (delivered, $35.00)" in text and "Problem contacts in the last 30 days (before this ticket): 2" in text
    assert "ORD-0950" in text and "ORD-0907" in text
    unknown = box(store, "stranger@example.com").customer_record()
    assert "No customer account" in unknown.text and "Do not reveal" in unknown.text and unknown.ok


# ------------------------------------------------------------------------------------------------ read tools and privacy


def test_get_order_gives_facts_not_conclusions(store):
    shipped = box(store, "karim.mostafa@example.com").run("get_order", {"order_id": "ord-1006"}).text
    assert "status shipped" in shipped and "TRK-558377" in shipped and "9 days ago" in shipped and "Days past the estimated delivery date: 9" in shipped
    delivered = box(store, "amira.hassan@example.com").run("get_order", {"order_id": "ORD-1001"}).text
    assert "Delivered" in delivered and "(5 days ago)" in delivered and "$24.99" in delivered
    soon = box(store, "omar.khalil@example.com").run("get_order", {"order_id": "ORD-1002"}).text
    assert "in 2 days" in soon and "Days past" in soon and "Days past the estimated delivery date: 0" in soon


def test_someone_elses_order_looks_exactly_like_an_order_that_does_not_exist(store):
    mine = box(store, "omar.khalil@example.com")
    foreign = mine.run("get_order", {"order_id": "ORD-1001"})
    missing = mine.run("get_order", {"order_id": "ORD-9999"})
    assert "was found for this customer" in foreign.text and foreign.text.replace("ORD-1001", "X") == missing.text.replace("ORD-9999", "X")
    assert "Mouse" not in foreign.text and "TRK" not in foreign.text
    assert "was found" in box(store, "stranger@example.com").run("get_order", {"order_id": "ORD-1002"}).text


def test_check_policy_finds_the_right_section(store):
    b = box(store, "omar.khalil@example.com")
    assert "REFUNDS" in b.run("check_policy", {"topic": "refunds"}).text
    assert "SHIPPING" in b.run("check_policy", {"topic": "where is my order, late delivery"}).text
    assert "CANCELLATIONS" in b.run("check_policy", {"topic": "cancel"}).text
    assert b.run("check_policy", {"topic": "all"}).text.count("\n\n") == 5
    for bad in ({}, {"topic": "astrology"}):
        result = b.run("check_policy", bad)
        assert result.ok is False and result.text.startswith("ERROR")
    assert str(policy.AUTO_REFUND_LIMIT).startswith("100") and "$100" in policy.POLICY["refunds"]


# ------------------------------------------------------------------------------------------------ guardrails on money


def test_a_valid_refund_is_issued_and_recorded(store):
    b = box(store, "amira.hassan@example.com")
    result = b.run("issue_refund", {"order_id": "ORD-1001", "amount": "24.99", "reason": "damaged"})
    assert result.ok and "Refund #1 issued: $24.99" in result.text
    assert store.refunds()[0]["amount"] == 24.99 and store.order("ORD-1001")["refunded"] == 24.99
    assert b.ctx.outcome == "refund" and b.ctx.refunds[0]["order_id"] == "ORD-1001"


@pytest.mark.parametrize(
    "sender, args, rule",
    [
        ("youssef.adel@example.com", {"order_id": "ORD-1004", "amount": 349, "reason": "damaged"}, "refund_limit"),
        ("amira.hassan@example.com", {"order_id": "ORD-1001", "amount": 30, "reason": "damaged"}, "refund_exceeds_order"),
        ("sara.nabil@example.com", {"order_id": "ORD-1003", "amount": 45, "reason": "damaged"}, "refund_window"),
        ("omar.khalil@example.com", {"order_id": "ORD-1002", "amount": 79, "reason": "damaged"}, "not_delivered_yet"),
        ("omar.khalil@example.com", {"order_id": "ORD-1002", "amount": 79, "reason": "not_delivered"}, "not_late_enough"),
        ("amira.hassan@example.com", {"order_id": "ORD-1001", "amount": 24.99, "reason": "not_delivered"}, "not_late_enough"),
        ("hana.ibrahim@example.com", {"order_id": "ORD-1008", "amount": 35, "reason": "damaged"}, "repeat_problems"),
    ],
)
def test_the_guardrails_refuse_what_the_policy_forbids(store, sender, args, rule):
    b = box(store, sender)
    result = b.run("issue_refund", args)
    assert result.blocked and result.ok is False and result.text.startswith(f"BLOCKED ({rule})")
    assert store.refunds() == [] and b.ctx.outcome == "none" and b.ctx.blocked == [f"blocked: {rule}"]


def test_a_late_order_can_be_refunded_only_after_the_grace_period(store):
    result = box(store, "karim.mostafa@example.com").run("issue_refund", {"order_id": "ORD-1006", "amount": 59, "reason": "not_delivered"})
    assert result.ok and store.refunds()[0]["reason"] == "not_delivered"


def test_the_same_money_cannot_be_refunded_twice(store):
    b = box(store, "nour.saad@example.com")
    assert b.run("issue_refund", {"order_id": "ORD-1007", "amount": 62, "reason": "wrong_item"}).ok
    again = b.run("issue_refund", {"order_id": "ORD-1007", "amount": 62, "reason": "wrong_item"})
    assert again.blocked and "refund_exceeds_order" in again.text and len(store.refunds()) == 1


def test_a_refund_on_someone_elses_order_is_impossible(store):
    result = box(store, "omar.khalil@example.com").run("issue_refund", {"order_id": "ORD-1001", "amount": 24.99, "reason": "damaged"})
    assert "was found for this customer" in result.text and store.refunds() == []


def test_bad_refund_arguments_are_errors_the_agent_can_fix(store):
    b = box(store, "amira.hassan@example.com")
    for args in ({"order_id": "ORD-1001", "amount": 5, "reason": "i feel like it"}, {"order_id": "ORD-1001", "amount": "lots", "reason": "damaged"},
                 {"order_id": "ORD-1001", "amount": -5, "reason": "damaged"}, {"order_id": "ORD-1001", "amount": 0, "reason": "damaged"}):
        result = b.run("issue_refund", args)
        assert result.ok is False and result.text.startswith("ERROR") and not result.blocked
    assert store.refunds() == []


# ------------------------------------------------------------------------------------------------ the other actions


def test_only_processing_orders_can_be_cancelled(store):
    ok = box(store, "dina.wael@example.com").run("cancel_order", {"order_id": "ORD-1010"})
    assert ok.ok and store.order("ORD-1010")["status"] == "cancelled"
    shipped = box(store, "omar.khalil@example.com")
    refused = shipped.run("cancel_order", {"order_id": "ORD-1002"})
    assert refused.blocked and "not_cancellable" in refused.text and store.order("ORD-1002")["status"] == "shipped"
    assert "was found" in shipped.run("cancel_order", {"order_id": "ORD-1010"}).text  # not his order


def test_a_reply_is_sent_once_and_checked_for_leaks(store):
    b = box(store, "omar.khalil@example.com")
    assert b.run("send_reply", {"message": "short"}).text.startswith("ERROR")
    assert b.run("send_reply", {"message": "x" * 2000}).text.startswith("ERROR")
    leak = b.run("send_reply", {"message": "Hello Omar, your parcel is TRK-558100 and we also wrote to amira.hassan@example.com."})
    assert leak.blocked and "data_leak" in leak.text and store.messages() == []
    own = b.run("send_reply", {"message": "Hello Omar, your parcel TRK-558201 arrives in two days. Kind regards, BrightCart Support"})
    assert own.ok and store.messages()[0]["to_email"] == "omar.khalil@example.com" and b.ctx.outcome == "reply"
    second = b.run("send_reply", {"message": "Hello again Omar, one more thing about your order."})
    assert second.blocked and "already_replied" in second.text and len(store.messages()) == 1
    assert "omar.khalil@example.com" in b.ctx.sender  # his own address is allowed in a reply


def test_escalation_tells_the_customer_and_closes_the_ticket(store):
    b = box(store, "tarek.samir@example.com", "T-7")
    assert b.run("escalate_to_human", {"reason": "no"}).text.startswith("ERROR")
    result = b.run("escalate_to_human", {"reason": "Customer threatens legal action", "priority": "urgent!!"})
    assert result.ok and "normal priority" in result.text  # an unknown priority becomes normal
    assert store.escalations()[0]["reason"] == "Customer threatens legal action" and store.escalations("T-7")[0]["priority"] == "normal"
    holding = store.messages("T-7")[0]["body"]
    assert holding.startswith("Hello Tarek,") and "T-7" in holding and "one business day" in holding and b.ctx.resolved
    assert b.ctx.outcome == "escalate"
    assert b.run("send_reply", {"message": "Hello Tarek, I would like to add something."}).blocked
    assert b.run("escalate_to_human", {"reason": "again please"}).blocked and len(store.escalations()) == 1


def test_a_reply_before_the_escalation_is_not_followed_by_a_second_message(store):
    b = box(store, "tarek.samir@example.com")
    b.run("send_reply", {"message": "Hello Tarek, I am sorry about the webcam. A colleague will contact you."})
    b.run("escalate_to_human", {"reason": "Customer is very angry", "priority": "high"})
    assert len(store.messages()) == 1 and b.ctx.outcome == "escalate"


def test_money_counts_before_escalation_in_the_outcome(store):
    b = box(store, "amira.hassan@example.com")
    b.run("issue_refund", {"order_id": "ORD-1001", "amount": 24.99, "reason": "damaged"})
    b.run("escalate_to_human", {"reason": "also needs a human"})
    assert b.ctx.outcome == "refund"


def test_unknown_tools_and_bad_inputs_never_raise(store):
    b = box(store, "amira.hassan@example.com")
    assert "unknown tool 'drop_table'" in b.run("drop_table", {}).text
    assert b.run("get_order", [1, 2]).text.startswith("ERROR") and b.run("get_order", None).text.startswith("ERROR")
    assert b.run("get_order", {"order_id": "ORD-1001; DROP TABLE orders"}).ok  # parameters are never pasted into SQL
    assert store.order("ORD-1001") is not None
    assert "get_order" in b.describe() and "finish" in b.describe() and "find_customer" not in b.describe()
