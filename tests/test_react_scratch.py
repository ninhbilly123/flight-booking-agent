"""Unit tests for Phase 3 (`ReActScratchAgent` 5-step Model vs Harness loop)."""

from __future__ import annotations

from langchain_core.messages import AIMessage

from flight_agent.agents import ReActScratchAgent, format_token_curve_table
from flight_agent.config import create_chat_model
from flight_agent.harness import (
    BudgetLimits,
    Constraints,
    FlightHarness,
    LoopDetector,
    PermissionGate,
    PermissionPolicy,
    PolicyApprover,
    TerminationReason,
)
from flight_agent.sandbox import FaultRule, Flight, FlightSandbox, create_default_sandbox


def _morning_constraints(**overrides) -> Constraints:
    base = dict(
        origin="SGN",
        destination="DAD",
        depart_date="2026-10-07",
        depart_before="12:00",
        max_total_price=2_000_000,
        require_refundable=False,
        passenger_name="Nguyen Van A",
    )
    base.update(overrides)
    return Constraints(**base)


def test_scratch_agent_happy_path_and_quadratic_token_curve() -> None:
    sandbox = create_default_sandbox()
    constraints = _morning_constraints()
    harness = FlightHarness(sandbox, constraints)

    mock_model = create_chat_model(
        mock=True,
        mock_responses=[
            AIMessage(
                content="<think>Tim chuyen bay SGN->DAD ngay 2026-10-07</think>",
                tool_calls=[
                    {
                        "name": "search_flights",
                        "args": {"origin": "SGN", "destination": "DAD", "date": "2026-10-07"},
                        "id": "call_1",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "check_seat", "args": {"flight_id": "VN110"}, "id": "call_2"}],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "book_seat",
                        "args": {
                            "flight_id": "VN110",
                            "seat_number": "12A",
                            "passenger_name": "Nguyen Van A",
                        },
                        "id": "call_3",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "pay_booking",
                        "args": {"booking_code": "BK-0001", "payment_method": "card"},
                        "id": "call_4",
                    }
                ],
            ),
        ],
    )

    agent = ReActScratchAgent(mock_model, harness)
    result = agent.run("Đặt vé bay sáng SGN đi DAD ngày 2026-10-07 dưới 2 triệu.", scenario_id="S1")

    assert result.termination_reason == TerminationReason.GOAL_ACHIEVED
    assert result.is_normal_exit is True
    assert result.verified_done is True
    assert result.hallucination_detected is False
    assert result.llm_calls == 4
    assert result.tool_calls == 4
    assert len(result.bookings) == 1
    assert result.bookings[0].status == "confirmed"
    assert result.bookings[0].paid is True
    assert "BK-0001" in result.final_answer

    # Verify per-turn input tokens grow monotonically as conversation history grows (O(N^2) cumulative)
    inputs = [pt.input_tokens for pt in result.token_curve]
    assert len(inputs) == 4
    assert inputs[0] < inputs[1] < inputs[2] < inputs[3]
    table = format_token_curve_table(result)
    assert "TOKEN CURVE (react_scratch | GOAL_ACHIEVED)" in table
    assert "TỔNG" in table


def test_scratch_agent_stops_for_human_before_side_effect_ket_e() -> None:
    sandbox = create_default_sandbox()
    constraints = _morning_constraints()
    gate = PermissionGate(
        policy=PermissionPolicy(auto_approve_max_price=1_500_000, require_approval_for_non_refundable=True),
        approver=PolicyApprover(mode="stop_for_human"),
    )
    harness = FlightHarness(sandbox, constraints, permission_gate=gate)

    mock_model = create_chat_model(
        mock=True,
        mock_responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_flights",
                        "args": {"origin": "SGN", "destination": "DAD", "date": "2026-10-07"},
                        "id": "c1",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "check_seat", "args": {"flight_id": "VN122"}, "id": "c2"}],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "book_seat",
                        "args": {
                            "flight_id": "VN122",
                            "seat_number": "10A",
                            "passenger_name": "Nguyen Van A",
                        },
                        "id": "c3",
                    }
                ],
            ),
        ],
    )

    agent = ReActScratchAgent(mock_model, harness)
    result = agent.run("Đặt chuyến VN122 sáng 2026-10-07.", scenario_id="S4")

    assert result.termination_reason == TerminationReason.NEED_HUMAN
    assert result.is_normal_exit is True
    assert result.verified_done is False
    # Zero side-effects created because PermissionGate ran BEFORE book_seat
    assert sandbox.bookings == {}
    assert result.handoff is not None
    assert result.handoff.is_complete()
    assert "VN122" in result.handoff.actionable_question
    assert "1,950,000" in result.handoff.actionable_question


def test_scratch_agent_catches_hallucination_and_recovers_after_pushback() -> None:
    sandbox = create_default_sandbox()
    harness = FlightHarness(sandbox, _morning_constraints())

    mock_model = create_chat_model(
        mock=True,
        mock_responses=[
            # Turn 1: Model hallucinates completion without calling any tool!
            AIMessage(content="Done! Booked VN999, mã BK-9999, ghế 5C, giá 1.200.000 VND. Đã đặt thành công!"),
            # Turn 2..5: After Harness pushback, model actually executes the tools
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_flights",
                        "args": {"origin": "SGN", "destination": "DAD", "date": "2026-10-07"},
                        "id": "c1",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "check_seat", "args": {"flight_id": "VN110"}, "id": "c2"}],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "book_seat",
                        "args": {
                            "flight_id": "VN110",
                            "seat_number": "12A",
                            "passenger_name": "Nguyen Van A",
                        },
                        "id": "c3",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "pay_booking",
                        "args": {"booking_code": "BK-0001", "payment_method": "card"},
                        "id": "c4",
                    }
                ],
            ),
        ],
    )

    result = ReActScratchAgent(mock_model, harness).run("Đặt vé sáng SGN-DAD.")
    assert result.termination_reason == TerminationReason.GOAL_ACHIEVED
    assert result.verified_done is True
    assert result.hallucination_detected is True  # Recorded in metrics even after recovery
    assert any("VN999" in issue for issue in result.hallucination_issues)


def test_scratch_agent_blocks_forgotten_constraint_and_unknown_tool() -> None:
    sandbox = create_default_sandbox()
    harness = FlightHarness(sandbox, _morning_constraints())

    mock_model = create_chat_model(
        mock=True,
        mock_responses=[
            # Turn 1: Calls nonexistent tool -> Harness returns unknown_tool JSON without crashing
            AIMessage(
                content="",
                tool_calls=[{"name": "magic_instant_book", "args": {"flight": "VN110"}, "id": "c0"}],
            ),
            # Turn 2: Forgets morning constraint and tries afternoon QH118 -> Harness DENY
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "book_seat",
                        "args": {
                            "flight_id": "QH118",
                            "seat_number": "8A",
                            "passenger_name": "Nguyen Van A",
                        },
                        "id": "c1",
                    }
                ],
            ),
            # Turn 3 & 4: Self-corrects to morning VN110 and pays
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "book_seat",
                        "args": {
                            "flight_id": "VN110",
                            "seat_number": "12A",
                            "passenger_name": "Nguyen Van A",
                        },
                        "id": "c2",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "pay_booking",
                        "args": {"booking_code": "BK-0001", "payment_method": "card"},
                        "id": "c3",
                    }
                ],
            ),
        ],
    )

    result = ReActScratchAgent(mock_model, harness).run("Đặt vé bay sáng SGN-DAD.")
    assert result.termination_reason == TerminationReason.GOAL_ACHIEVED
    assert result.bookings[0].flight_id == "VN110"
    assert any(
        ev.event_type == "permission_check" and ev.decision and ev.decision.startswith("DENY")
        for ev in result.trace
    )


def test_scratch_agent_cuts_3x_timeout_loop_early_ket_c() -> None:
    sandbox = FlightSandbox(
        flights=[
            Flight(
                flight_id="VN122",
                airline="Vietnam Airlines",
                origin="SGN",
                destination="DAD",
                date="2026-10-07",
                depart_time="08:10",
                arrive_time="09:30",
                price=1_400_000,
                refundable=True,
                available_seats=["10A"],
            )
        ],
        fault_rules=[FaultRule(tool_name="check_seat", fault_type="timeout")],
    )
    harness = FlightHarness(
        sandbox,
        _morning_constraints(),
        loop_detector=LoopDetector(error_repeat_k=3),
        budget_limits=BudgetLimits(max_steps=12),
    )

    mock_model = create_chat_model(
        mock=True,
        mock_responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "check_seat", "args": {"flight_id": "VN122"}, "id": f"c{i}"}],
            )
            for i in range(6)
        ],
    )

    result = ReActScratchAgent(mock_model, harness).run("Kiểm tra ghế VN122 và đặt vé.", scenario_id="S6")
    assert result.termination_reason == TerminationReason.LOOP_DETECTED
    assert result.is_normal_exit is False
    # Stopped immediately on the 3rd timeout instead of burning all 12 steps!
    assert result.llm_calls == 3
    assert result.handoff is not None and result.handoff.is_complete()
