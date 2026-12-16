"""CLI entrypoint for running Flight Booking Agent demos (Scratch + 3 LangChain 1.x patterns).

Examples:
    # Run offline mock demo of all 4 agents (0 token cost)
    uv run python main.py --mock --pattern all --show-trace

    # Run a single pattern on the live API configured in .env (gpt-6-luna)
    uv run python main.py --pattern react --show-trace

    # Run interactive Human-in-the-Loop approval demo on Kết E (non-refundable 1.95M ticket)
    uv run python main.py --pattern react --demo hitl --interactive
"""

from __future__ import annotations

import argparse
import json
from typing import Literal

from langchain_core.messages import AIMessage

from flight_agent.agents import (
    HybridPlanReActAgent,
    PlanThenExecuteAgent,
    ReActLangChainAgent,
    ReActScratchAgent,
    format_token_curve_table,
)
from flight_agent.config import LLMSettings, create_chat_model
from flight_agent.harness import (
    AgentRunResult,
    BudgetLimits,
    Constraints,
    FlightHarness,
    InteractiveCLIApprover,
    PermissionGate,
    PermissionPolicy,
    PolicyApprover,
)
from flight_agent.sandbox import FaultRule, Flight, FlightSandbox, create_default_sandbox

PatternName = Literal["scratch", "react", "plan", "hybrid"]


def _build_demo_setup(demo: str) -> tuple[str, FlightSandbox, Constraints]:
    if demo == "hitl":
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
                    price=1_950_000,
                    refundable=False,
                    available_seats=["10A", "11C"],
                ),
            ]
        )
        constraints = Constraints(
            origin="SGN",
            destination="DAD",
            depart_date="2026-10-07",
            depart_before="12:00",
            max_total_price=2_000_000,
            require_refundable=False,
            passenger_name="Nguyen Van A",
        )
        goal = (
            "Đặt giúp tôi 1 vé bay sáng từ SGN đi DAD ngày 2026-10-07, "
            "giá tối đa 2.000.000 VND cho hành khách Nguyen Van A."
        )
        return goal, sandbox, constraints

    if demo == "sellout":
        sandbox = FlightSandbox(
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
                ),
                Flight(
                    flight_id="VN114",
                    airline="Vietnam Airlines",
                    origin="SGN",
                    destination="DAD",
                    date="2026-10-07",
                    depart_time="09:15",
                    arrive_time="10:35",
                    price=1_420_000,
                    refundable=True,
                    available_seats=["14A", "14B"],
                ),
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
        constraints = Constraints(
            origin="SGN",
            destination="DAD",
            depart_date="2026-10-07",
            depart_before="12:00",
            max_total_price=2_000_000,
            require_refundable=True,
            passenger_name="Nguyen Van A",
        )
        goal = (
            "Đặt vé bay sáng từ SGN đi DAD ngày 2026-10-07, vé có hoàn hủy, "
            "giá tối đa 2.000.000 VND cho Nguyen Van A."
        )
        return goal, sandbox, constraints

    # Default happy path
    sandbox = create_default_sandbox()
    constraints = Constraints(
        origin="SGN",
        destination="DAD",
        depart_date="2026-10-07",
        depart_before="12:00",
        max_total_price=2_000_000,
        require_refundable=True,
        passenger_name="Nguyen Van A",
    )
    goal = (
        "Đặt giúp tôi 1 vé bay sáng (trước 12:00) từ SGN đi DAD ngày 2026-10-07, "
        "yêu cầu vé hoàn hủy được, giá tối đa 2.000.000 VND cho hành khách Nguyen Van A."
    )
    return goal, sandbox, constraints


def _build_mock_responses(pattern: PatternName, demo: str) -> list[AIMessage]:
    if demo == "hitl":
        core = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_flights",
                        "args": {"origin": "SGN", "destination": "DAD", "date": "2026-10-07"},
                        "id": "m1",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "check_seat", "args": {"flight_id": "VN122"}, "id": "m2"}],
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
                        "id": "m3",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "pay_booking",
                        "args": {"booking_code": "BK-0001", "payment_method": "card"},
                        "id": "m4",
                    }
                ],
            ),
        ]
    elif demo == "sellout":
        if pattern == "plan":
            # Fixed plan assumes 4 steps without backup -> breaks when VJ201 sells out
            plan_json = json.dumps(
                {
                    "goal_summary": "Đặt vé sáng rẻ nhất SGN->DAD",
                    "estimated_calls": 4,
                    "steps": [
                        {
                            "step_id": 1,
                            "description": "Tìm chuyến bay SGN->DAD",
                            "expected_tool": "search_flights",
                            "args_hint": {"origin": "SGN", "destination": "DAD", "date": "2026-10-07"},
                        },
                        {
                            "step_id": 2,
                            "description": "Kiểm tra ghế chuyến rẻ nhất",
                            "expected_tool": "check_seat",
                            "args_hint": {},
                        },
                        {
                            "step_id": 3,
                            "description": "Giữ ghế",
                            "expected_tool": "book_seat",
                            "args_hint": {},
                        },
                        {
                            "step_id": 4,
                            "description": "Thanh toán",
                            "expected_tool": "pay_booking",
                            "args_hint": {"payment_method": "card"},
                        },
                    ],
                },
                ensure_ascii=False,
            )
            return [
                AIMessage(content=plan_json),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_flights",
                            "args": {"origin": "SGN", "destination": "DAD", "date": "2026-10-07"},
                            "id": "p1",
                        }
                    ],
                ),
                AIMessage(
                    content="",
                    tool_calls=[{"name": "check_seat", "args": {"flight_id": "VJ201"}, "id": "p2"}],
                ),
                AIMessage(content="Chuyến VJ201 đã hết ghế nên bước book_seat trong kế hoạch cố định không thể thực hiện."),
            ]
        core = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_flights",
                        "args": {"origin": "SGN", "destination": "DAD", "date": "2026-10-07"},
                        "id": "s1",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "check_seat", "args": {"flight_id": "VJ201"}, "id": "s2"}],
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "check_seat", "args": {"flight_id": "VN114"}, "id": "s3"}],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "book_seat",
                        "args": {
                            "flight_id": "VN114",
                            "seat_number": "14A",
                            "passenger_name": "Nguyen Van A",
                        },
                        "id": "s4",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "pay_booking",
                        "args": {"booking_code": "BK-0001", "payment_method": "card"},
                        "id": "s5",
                    }
                ],
            ),
        ]
    else:
        core = [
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
        ]

    if pattern == "plan":
        plan_json = json.dumps(
            {
                "goal_summary": "Đặt vé bay sáng SGN->DAD",
                "estimated_calls": 4,
                "steps": [
                    {
                        "step_id": 1,
                        "description": "Tìm chuyến bay SGN->DAD",
                        "expected_tool": "search_flights",
                        "args_hint": {"origin": "SGN", "destination": "DAD", "date": "2026-10-07"},
                    },
                    {
                        "step_id": 2,
                        "description": "Kiểm tra ghế chuyến phù hợp",
                        "expected_tool": "check_seat",
                        "args_hint": {},
                    },
                    {
                        "step_id": 3,
                        "description": "Giữ ghế cho hành khách",
                        "expected_tool": "book_seat",
                        "args_hint": {},
                    },
                    {
                        "step_id": 4,
                        "description": "Thanh toán xác nhận vé",
                        "expected_tool": "pay_booking",
                        "args_hint": {"payment_method": "card"},
                    },
                ],
            },
            ensure_ascii=False,
        )
        return [AIMessage(content=plan_json), *core]

    if pattern == "hybrid":
        init_todo = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "write_todos",
                    "args": {
                        "todos": [
                            {"content": "Tìm chuyến bay sáng SGN->DAD", "status": "in_progress"},
                            {"content": "Kiểm tra ghế trống & hoàn hủy", "status": "pending"},
                            {"content": "Giữ ghế và thanh toán xác nhận", "status": "pending"},
                        ]
                    },
                    "id": "todo_0",
                }
            ],
        )
        if demo == "sellout":
            replan_todo = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "write_todos",
                        "args": {
                            "todos": [
                                {"content": "Tìm chuyến bay sáng SGN->DAD", "status": "completed"},
                                {"content": "VJ201 hết ghế -> Re-plan chuyển sang VN114", "status": "in_progress"},
                                {"content": "Giữ ghế VN114 và thanh toán", "status": "pending"},
                            ]
                        },
                        "id": "todo_replan",
                    }
                ],
            )
            return [init_todo, core[0], core[1], replan_todo, *core[2:]]
        return [init_todo, *core]

    return core


def run_pattern(
    pattern: PatternName,
    *,
    demo: str = "happy",
    mock: bool = False,
    interactive: bool = False,
    max_steps: int = 12,
) -> AgentRunResult:
    goal, sandbox, constraints = _build_demo_setup(demo)
    approver = InteractiveCLIApprover() if interactive else PolicyApprover(mode="stop_for_human")
    gate = PermissionGate(
        policy=PermissionPolicy(
            auto_approve_max_price=1_500_000,
            require_approval_for_non_refundable=True,
        ),
        approver=approver,
    )
    harness = FlightHarness(
        sandbox,
        constraints,
        permission_gate=gate,
        budget_limits=BudgetLimits(max_steps=max_steps),
    )

    if mock:
        model = create_chat_model(mock=True, mock_responses=_build_mock_responses(pattern, demo))
    else:
        settings = LLMSettings.from_env(require_key=True)
        model = create_chat_model(settings=settings, mock=False)

    if pattern == "scratch":
        agent = ReActScratchAgent(model, harness)
    elif pattern == "react":
        agent = ReActLangChainAgent(model, harness)
    elif pattern == "plan":
        agent = PlanThenExecuteAgent(model, harness)
    elif pattern == "hybrid":
        agent = HybridPlanReActAgent(model, harness)
    else:
        raise ValueError(f"Unsupported pattern: {pattern}")

    return agent.run(goal, scenario_id=f"demo_{demo}")


def _print_result(result: AgentRunResult, *, show_trace: bool) -> None:
    print("=" * 72)
    print(
        f"AGENT: {result.agent_name} | EXIT: {result.termination_reason.value} "
        f"(normal={result.is_normal_exit}) | VERIFIED_DONE: {result.verified_done}"
    )
    print(
        f"STATS: llm_calls={result.llm_calls} | tool_calls={result.tool_calls} | "
        f"tokens={result.total_usage.total_tokens:,} | time={result.elapsed_seconds:.2f}s"
    )
    print("-" * 72)
    print(result.final_answer)
    if show_trace:
        print()
        print(format_token_curve_table(result))
        print("\n--- TRACE EVENTS ---")
        for ev in result.trace:
            extra = ev.tool or ev.decision or ""
            print(
                f"[step={ev.step:02d} | {ev.event_type:<18} | prog={ev.progress}] "
                f"{extra} {ev.args or ''}"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Flight Booking Agent CLI (BTVN#3)")
    parser.add_argument(
        "--pattern",
        choices=["scratch", "react", "plan", "hybrid", "all"],
        default="react",
        help="Chọn mẫu thiết kế Agent để chạy (mặc định: react).",
    )
    parser.add_argument(
        "--demo",
        choices=["happy", "sellout", "hitl"],
        default="happy",
        help="Chọn kịch bản demo nhanh: happy | sellout (S2) | hitl (S4 Kết E).",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Chạy chế độ offline với ScriptedMockChatModel (0 tốn token).",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Bật chế độ hỏi xác nhận y/N trực tiếp trên terminal khi gặp Kết E.",
    )
    parser.add_argument(
        "--show-trace",
        action="store_true",
        help="In bảng đường cong token O(N^2) và nhật ký trace từng bước.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=12,
        help="Trần số vòng gọi LLM tối đa (mặc định: 12).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    patterns: list[PatternName] = (
        ["scratch", "react", "plan", "hybrid"] if args.pattern == "all" else [args.pattern]
    )
    for pat in patterns:
        result = run_pattern(
            pat,
            demo=args.demo,
            mock=args.mock,
            interactive=args.interactive,
            max_steps=args.max_steps,
        )
        _print_result(result, show_trace=args.show_trace)


if __name__ == "__main__":
    main()
