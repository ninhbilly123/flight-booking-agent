"""Unit tests for Phase 1 (`FlightSandbox` and 5 LangChain `@tool` wrappers)."""

from __future__ import annotations

import json

from flight_agent.config import create_chat_model
from flight_agent.sandbox import FaultRule, Flight, FlightSandbox, create_default_sandbox
from flight_agent.tools import TOOL_RISK_LEVELS, create_flight_tools


def _tool_map(sandbox: FlightSandbox) -> dict:
    return {t.name: t for t in create_flight_tools(sandbox)}


def test_full_happy_path_via_langchain_tools() -> None:
    sandbox = create_default_sandbox()
    tools = _tool_map(sandbox)

    assert set(tools.keys()) == set(TOOL_RISK_LEVELS.keys())

    search_res = json.loads(
        tools["search_flights"].invoke(
            {"origin": "sgn", "destination": "dad", "date": "2026-10-07"}
        )
    )
    assert search_res["status"] == "ok"
    assert search_res["count"] == 3
    assert [f["flight_id"] for f in search_res["flights"]] == ["VN110", "VN122", "QH118"]

    seat_res = json.loads(tools["check_seat"].invoke({"flight_id": "VN110"}))
    assert seat_res["status"] == "ok"
    assert "12A" in seat_res["available_seats"]
    assert seat_res["refundable"] is True

    book_res = json.loads(
        tools["book_seat"].invoke(
            {"flight_id": "VN110", "seat_number": "12A", "passenger_name": "Nguyen Van A"}
        )
    )
    assert book_res["status"] == "ok"
    code = book_res["booking"]["booking_code"]
    assert code == "BK-0001"
    assert book_res["booking"]["status"] == "held"
    assert book_res["booking"]["paid"] is False
    # Seat 12A should be removed from available seats immediately
    assert "12A" not in sandbox.flights["VN110"].available_seats

    pay_res = json.loads(
        tools["pay_booking"].invoke({"booking_code": code, "payment_method": "card"})
    )
    assert pay_res["status"] == "ok"
    assert pay_res["booking"]["status"] == "confirmed"
    assert pay_res["booking"]["paid"] is True
    assert pay_res["booking"]["amount_paid"] == 1_350_000

    get_res = json.loads(tools["get_booking"].invoke({"booking_code": code}))
    assert get_res["status"] == "ok"
    assert get_res["booking"]["status"] == "confirmed"
    assert get_res["booking"]["paid"] is True
    assert len(sandbox.action_log) == 5


def test_invalid_params_return_actionable_hints() -> None:
    sandbox = create_default_sandbox()
    tools = _tool_map(sandbox)

    bad_date = json.loads(
        tools["search_flights"].invoke({"origin": "SGN", "destination": "DAD", "date": "07/10"})
    )
    assert bad_date["status"] == "invalid_param"
    assert bad_date["param"] == "date"
    assert "YYYY-MM-DD" in bad_date["hint"]

    unpadded_date = json.loads(
        tools["search_flights"].invoke({"origin": "SGN", "destination": "DAD", "date": "2026-10-7"})
    )
    assert unpadded_date["status"] == "invalid_param"

    bad_airport = json.loads(
        tools["search_flights"].invoke(
            {"origin": "Hồ Chí Minh", "destination": "DAD", "date": "2026-10-07"}
        )
    )
    assert bad_airport["status"] == "invalid_param"
    assert bad_airport["param"] == "origin"
    assert "SGN" in bad_airport["hint"]

    same_route = json.loads(
        tools["search_flights"].invoke(
            {"origin": "SGN", "destination": "SGN", "date": "2026-10-07"}
        )
    )
    assert same_route["status"] == "invalid_param"
    assert same_route["param"] == "destination"

    bad_method = json.loads(
        tools["pay_booking"].invoke({"booking_code": "BK-0001", "payment_method": "crypto"})
    )
    assert bad_method["status"] == "invalid_param"
    assert bad_method["param"] == "payment_method"


def test_distinguishes_true_empty_results_from_service_timeout() -> None:
    sandbox = create_default_sandbox()
    tools = _tool_map(sandbox)

    # No flights on this date -> status="ok", flights=[]
    empty_res = json.loads(
        tools["search_flights"].invoke(
            {"origin": "SGN", "destination": "HAN", "date": "2026-12-25"}
        )
    )
    assert empty_res["status"] == "ok"
    assert empty_res["count"] == 0
    assert empty_res["flights"] == []

    # Timeout injected -> status="error", error="timeout"
    timeout_sandbox = FlightSandbox(
        flights=[],
        fault_rules=[FaultRule(tool_name="search_flights", fault_type="timeout")],
    )
    err_res = timeout_sandbox.search_flights("SGN", "DAD", "2026-10-07")
    assert err_res["status"] == "error"
    assert err_res["error"] == "timeout"
    assert "hint" in err_res


def test_duplicate_seat_booking_and_unknown_booking_payment() -> None:
    sandbox = create_default_sandbox()
    first = sandbox.book_seat("VN110", "12A", "Passenger 1")
    assert first["status"] == "ok"

    second = sandbox.book_seat("VN110", "12A", "Passenger 2")
    assert second["status"] == "error"
    assert second["error"] == "seat_unavailable"
    assert "12B" in second["available_seats"]

    unknown_pay = sandbox.pay_booking("BK-9999", "card")
    assert unknown_pay["status"] == "error"
    assert unknown_pay["error"] == "booking_not_found"


def test_fault_injection_transient_timeout_hard_timeout_and_sudden_sellout() -> None:
    # 1. Transient timeout (fires once, succeeds next)
    sb_transient = FlightSandbox(
        flights=[
            Flight(
                flight_id="VN110",
                airline="Vietnam Airlines",
                origin="SGN",
                destination="DAD",
                date="2026-10-07",
                depart_time="07:30",
                arrive_time="08:50",
                price=1_350_000,
                refundable=True,
                available_seats=["12A"],
            )
        ],
        fault_rules=[
            FaultRule(
                tool_name="check_seat",
                fault_type="timeout",
                target_flight_id="VN110",
                max_triggers=1,
            )
        ],
    )
    r1 = sb_transient.check_seat("VN110")
    r2 = sb_transient.check_seat("VN110")
    assert r1["status"] == "error" and r1["error"] == "timeout"
    assert r2["status"] == "ok" and r2["available_seats"] == ["12A"]

    # 2. Permanent timeout (fires every time)
    sb_hard = FlightSandbox(
        flights=[
            Flight(
                flight_id="VN122",
                airline="Vietnam Airlines",
                origin="SGN",
                destination="DAD",
                date="2026-10-07",
                depart_time="08:10",
                arrive_time="09:30",
                price=1_950_000,
                refundable=False,
                available_seats=["10A"],
            )
        ],
        fault_rules=[FaultRule(tool_name="check_seat", fault_type="timeout")],
    )
    for _ in range(3):
        res = sb_hard.check_seat("VN122")
        assert res["status"] == "error" and res["error"] == "timeout"

    # 3. Sudden sell-out on check_seat (Scenario S2 pattern)
    sb_sellout = FlightSandbox(
        flights=[
            Flight(
                flight_id="VJ201",
                airline="Vietjet Air",
                origin="SGN",
                destination="DAD",
                date="2026-10-07",
                depart_time="07:00",
                arrive_time="08:20",
                price=1_150_000,
                refundable=True,
                available_seats=["3A"],
            )
        ],
        fault_rules=[
            FaultRule(
                tool_name="check_seat",
                fault_type="sold_out_on_check",
                target_flight_id="VJ201",
                max_triggers=1,
            )
        ],
    )
    search_before = sb_sellout.search_flights("SGN", "DAD", "2026-10-07")
    assert search_before["flights"][0]["seats_remaining"] == 1
    check_after = sb_sellout.check_seat("VJ201")
    assert check_after["status"] == "ok"
    assert check_after["seats_remaining"] == 0
    assert check_after["available_seats"] == []
    assert "hết sạch ghế" in check_after["message"]


def test_sandbox_reset_and_bind_tools_compatibility() -> None:
    sandbox = create_default_sandbox()
    sandbox.book_seat("VN110", "12A", "Nguyen Van A")
    assert len(sandbox.bookings) == 1
    assert "12A" not in sandbox.flights["VN110"].available_seats

    sandbox.reset()
    assert sandbox.bookings == {}
    assert sandbox.action_log == []
    assert "12A" in sandbox.flights["VN110"].available_seats

    tools = create_flight_tools(sandbox)
    mock_llm = create_chat_model(mock=True)
    bound = mock_llm.bind_tools(tools)
    assert len(bound.bound_tools) == 5  # type: ignore[attr-defined]
