"""Integration tests for Phase 4: All 3 LangChain 1.x design patterns + Scratch comparison."""

from __future__ import annotations

import json

from langchain_core.messages import AIMessage

from flight_agent.agents import (
    HybridPlanReActAgent,
    PlanThenExecuteAgent,
    ReActLangChainAgent,
)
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
from main import run_pattern


def _morning_constraints(**overrides) -> Constraints:
    base = dict(
        origin="SGN",
        destination="DAD",
        depart_date="2026-10-07",
        depart_before="12:00",
        max_total_price=2_000_000,
        require_refundable=True,
        passenger_name="Nguyen Van A",
    )
    base.update(overrides)
    return Constraints(**base)


def test_all_four_patterns_succeed_on_happy_path_via_cli_runner() -> None:
    for pat in ("scratch", "react", "plan", "hybrid"):
        res = run_pattern(pat, demo="happy", mock=True)  # type: ignore[arg-type]
        assert res.termination_reason == TerminationReason.GOAL_ACHIEVED, f"Failed for {pat}"
        assert res.verified_done is True
        assert res.hallucination_detected is False
        assert len(res.bookings) == 1
        assert res.bookings[0].flight_id == "VN110"
        assert res.bookings[0].paid is True


def test_all_four_patterns_stop_for_human_on_hitl_ket_e() -> None:
    for pat in ("scratch", "react", "plan", "hybrid"):
        res = run_pattern(pat, demo="hitl", mock=True)  # type: ignore[arg-type]
        assert res.termination_reason == TerminationReason.NEED_HUMAN, f"Expected NEED_HUMAN for {pat}"
        assert res.is_normal_exit is True
        assert res.bookings == []  # No side-effect before approval
        assert res.handoff is not None and res.handoff.is_complete()
        assert "VN122" in res.handoff.actionable_question


def test_sellout_scenario_differentiates_plan_execute_vs_react_and_hybrid() -> None:
    # Plan-then-Execute has a fixed plan and fails to adapt when VJ201 suddenly sells out
    plan_res = run_pattern("plan", demo="sellout", mock=True)
    assert plan_res.termination_reason == TerminationReason.STALL_DETECTED
    assert plan_res.verified_done is False
    assert plan_res.handoff is not None and plan_res.handoff.is_complete()

    # ReAct adapts on the fly and books backup VN114
    react_res = run_pattern("react", demo="sellout", mock=True)
    assert react_res.termination_reason == TerminationReason.GOAL_ACHIEVED
    assert react_res.verified_done is True
    assert react_res.bookings[0].flight_id == "VN114"

    # Hybrid updates its TodoList plan and books backup VN114
    hybrid_res = run_pattern("hybrid", demo="sellout", mock=True)
    assert hybrid_res.termination_reason == TerminationReason.GOAL_ACHIEVED
    assert hybrid_res.verified_done is True
    assert hybrid_res.bookings[0].flight_id == "VN114"
    plan_events = [e for e in hybrid_res.trace if e.decision and "PLAN_UPDATE" in e.decision]
    assert len(plan_events) >= 2  # Initial plan + re-plan after sell-out!


def test_react_langchain_middleware_blocks_hallucination_and_cuts_timeout_loop() -> None:
    # 1. Hallucination pushback inside LangChain 1.x create_agent via after_model jump_to="model"
    sb = create_default_sandbox()
    harness = FlightHarness(sb, _morning_constraints())
    mock_model = create_chat_model(
        mock=True,
        mock_responses=[
            AIMessage(content="Done! Booked VN999 mã BK-9999 thành công!"),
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
                        "id": "h1",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "pay_booking",
                        "args": {"booking_code": "BK-0001", "payment_method": "card"},
                        "id": "h2",
                    }
                ],
            ),
        ],
    )
    res = ReActLangChainAgent(mock_model, harness).run("Đặt vé sáng VN110.")
    assert res.termination_reason == TerminationReason.GOAL_ACHIEVED
    assert res.hallucination_detected is True
    assert res.verified_done is True

    # 2. Loop cut-off (Kết C) inside create_agent via wrap_tool_call + before_model jump_to="end"
    sb_loop = FlightSandbox(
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
        fault_rules=[FaultRule(tool_name="check_seat", fault_type="timeout")],
    )
    harness_loop = FlightHarness(
        sb_loop,
        _morning_constraints(),
        loop_detector=LoopDetector(error_repeat_k=3),
        budget_limits=BudgetLimits(max_steps=12),
    )
    loop_model = create_chat_model(
        mock=True,
        mock_responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "check_seat", "args": {"flight_id": "VN110"}, "id": f"l{i}"}],
            )
            for i in range(6)
        ],
    )
    loop_res = ReActLangChainAgent(loop_model, harness_loop).run("Kiểm tra ghế VN110.")
    assert loop_res.termination_reason == TerminationReason.LOOP_DETECTED
    assert loop_res.llm_calls == 3


def test_plan_execute_human_plan_rejection_and_hybrid_todos_tracking() -> None:
    # Plan-then-Execute supports rejecting plan BEFORE any tool executes
    sb = create_default_sandbox()
    harness = FlightHarness(sb, _morning_constraints())
    plan_json = json.dumps(
        {
            "goal_summary": "Đặt vé sáng",
            "estimated_calls": 4,
            "steps": [
                {
                    "step_id": 1,
                    "description": "Tìm chuyến",
                    "expected_tool": "search_flights",
                    "args_hint": {"origin": "SGN", "destination": "DAD", "date": "2026-10-07"},
                }
            ],
        },
        ensure_ascii=False,
    )
    mock_plan_model = create_chat_model(mock=True, mock_responses=[AIMessage(content=plan_json)])
    agent = PlanThenExecuteAgent(mock_plan_model, harness, plan_approver=lambda plan: False)
    res = agent.run("Đặt vé sáng SGN-DAD.")
    assert res.termination_reason == TerminationReason.NEED_HUMAN
    assert res.tool_calls == 0
    assert agent.last_plan is not None and len(agent.last_plan.steps) == 1

    # Hybrid agent captures `last_todos` and `plan_update_count`
    sb2 = create_default_sandbox()
    h2 = FlightHarness(
        sb2,
        _morning_constraints(),
        permission_gate=PermissionGate(
            policy=PermissionPolicy(auto_approve_max_price=1_500_000),
            approver=PolicyApprover(mode="stop_for_human"),
        ),
    )
    mock_hyb = create_chat_model(
        mock=True,
        mock_responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "write_todos",
                        "args": {
                            "todos": [
                                {"content": "Đặt vé VN110", "status": "in_progress"},
                            ]
                        },
                        "id": "t1",
                    }
                ],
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
                        "id": "t2",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "pay_booking",
                        "args": {"booking_code": "BK-0001", "payment_method": "card"},
                        "id": "t3",
                    }
                ],
            ),
        ],
    )
    hyb_agent = HybridPlanReActAgent(mock_hyb, h2)
    hyb_res = hyb_agent.run("Đặt vé VN110.")
    assert hyb_res.termination_reason == TerminationReason.GOAL_ACHIEVED
    assert hyb_agent.plan_update_count == 1
    assert len(hyb_agent.last_todos) == 1
