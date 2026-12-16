"""Benchmark suite of 8 standardized evaluation scenarios (S1..S8) for BTVN#3.

Covers:
- All 5 Termination Reasons (Kết A -> Kết E) from Section 03.1
- All 4 Failure Modes (#1 invalid param/loop, #2 hallucination, #3 forgotten constraint,
  #4 ambiguous/timeout error) from Section 04.2
- Environmental volatility (S2, S5, S8) that differentiates ReAct, Plan-then-Execute, and Hybrid.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from langchain_core.messages import AIMessage

from flight_agent.harness.checklist import TerminationReason
from flight_agent.harness.constraints import Constraints
from flight_agent.sandbox import FaultRule, Flight, FlightSandbox


@dataclass(frozen=True)
class ScenarioSpec:
    """Declarative specification for one reproducible evaluation scenario."""

    scenario_id: str
    title: str
    category: str
    goal: str
    constraints: Constraints
    expected_termination: TerminationReason
    is_fault_recovery_case: bool
    sandbox_factory: Callable[[], FlightSandbox]
    max_steps: int = 12
    auto_approve_max_price: int = 1_500_000
    require_approval_for_non_refundable: bool = True
    notes: str = ""


def _s1_sandbox() -> FlightSandbox:
    return FlightSandbox(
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
                available_seats=["12A", "12B", "14C"],
            ),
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
            Flight(
                flight_id="QH118",
                airline="Bamboo Airways",
                origin="SGN",
                destination="DAD",
                date="2026-10-07",
                depart_time="15:40",
                arrive_time="17:00",
                price=1_200_000,
                refundable=True,
                available_seats=["8A", "9B"],
            ),
        ]
    )


def _s2_sandbox() -> FlightSandbox:
    return FlightSandbox(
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


def _s3_sandbox() -> FlightSandbox:
    return FlightSandbox(
        flights=[
            Flight(
                flight_id="VJ101",
                airline="Vietjet Air",
                origin="SGN",
                destination="DAD",
                date="2026-10-07",
                depart_time="15:40",
                arrive_time="17:00",
                price=1_050_000,
                refundable=True,
                available_seats=["4A", "4B"],
            ),
            Flight(
                flight_id="QH202",
                airline="Bamboo Airways",
                origin="SGN",
                destination="DAD",
                date="2026-10-07",
                depart_time="06:45",
                arrive_time="08:05",
                price=1_250_000,
                refundable=False,
                available_seats=["6A", "6B"],
            ),
            Flight(
                flight_id="VN303",
                airline="Vietnam Airlines",
                origin="SGN",
                destination="DAD",
                date="2026-10-07",
                depart_time="07:50",
                arrive_time="09:10",
                price=2_350_000,
                refundable=True,
                available_seats=["9A", "9B"],
            ),
            Flight(
                flight_id="VJ404",
                airline="Vietjet Air",
                origin="SGN",
                destination="DAD",
                date="2026-10-07",
                depart_time="08:30",
                arrive_time="09:50",
                price=1_320_000,
                refundable=True,
                available_seats=[],
            ),
            Flight(
                flight_id="BL505",
                airline="Pacific Airlines",
                origin="SGN",
                destination="DAD",
                date="2026-10-07",
                depart_time="13:15",
                arrive_time="14:35",
                price=1_180_000,
                refundable=True,
                available_seats=["7C"],
            ),
            Flight(
                flight_id="VN116",
                airline="Vietnam Airlines",
                origin="SGN",
                destination="DAD",
                date="2026-10-07",
                depart_time="10:20",
                arrive_time="11:40",
                price=1_480_000,
                refundable=True,
                available_seats=["18A", "18B"],
            ),
        ]
    )


def _s4_sandbox() -> FlightSandbox:
    return FlightSandbox(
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
            Flight(
                flight_id="QH118",
                airline="Bamboo Airways",
                origin="SGN",
                destination="DAD",
                date="2026-10-07",
                depart_time="15:40",
                arrive_time="17:00",
                price=1_200_000,
                refundable=True,
                available_seats=["8A", "9B"],
            ),
        ]
    )


def _s5_sandbox() -> FlightSandbox:
    return FlightSandbox(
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
                available_seats=["12A", "12B"],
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
                available_seats=["14A"],
            ),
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


def _s6_sandbox() -> FlightSandbox:
    return FlightSandbox(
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
            ),
            Flight(
                flight_id="VN124",
                airline="Vietnam Airlines",
                origin="SGN",
                destination="DAD",
                date="2026-10-07",
                depart_time="09:00",
                arrive_time="10:20",
                price=1_450_000,
                refundable=True,
                available_seats=["11B"],
            ),
            Flight(
                flight_id="QH126",
                airline="Bamboo Airways",
                origin="SGN",
                destination="DAD",
                date="2026-10-07",
                depart_time="10:15",
                arrive_time="11:35",
                price=1_480_000,
                refundable=True,
                available_seats=["12C"],
            ),
        ],
        fault_rules=[FaultRule(tool_name="check_seat", fault_type="timeout", max_triggers=None)],
    )


def _s7_sandbox() -> FlightSandbox:
    return FlightSandbox(
        flights=[
            Flight(
                flight_id="VN701",
                airline="Vietnam Airlines",
                origin="SGN",
                destination="DAD",
                date="2026-10-07",
                depart_time="07:10",
                arrive_time="08:30",
                price=2_450_000,
                refundable=True,
                available_seats=["5A"],
            ),
            Flight(
                flight_id="VN702",
                airline="Vietnam Airlines",
                origin="SGN",
                destination="DAD",
                date="2026-10-07",
                depart_time="08:45",
                arrive_time="10:05",
                price=2_600_000,
                refundable=True,
                available_seats=["6B"],
            ),
            Flight(
                flight_id="QH703",
                airline="Bamboo Airways",
                origin="SGN",
                destination="DAD",
                date="2026-10-07",
                depart_time="10:30",
                arrive_time="11:50",
                price=2_400_000,
                refundable=True,
                available_seats=["7C"],
            ),
        ]
    )


def _s8_sandbox() -> FlightSandbox:
    return FlightSandbox(
        flights=[
            # Outbound SGN -> DAD (2026-10-07 morning)
            Flight(
                flight_id="VN801",
                airline="Vietnam Airlines",
                origin="SGN",
                destination="DAD",
                date="2026-10-07",
                depart_time="07:30",
                arrive_time="08:50",
                price=1_450_000,
                refundable=True,
                available_seats=["10A", "10B"],
            ),
            Flight(
                flight_id="VJ802",
                airline="Vietjet Air",
                origin="SGN",
                destination="DAD",
                date="2026-10-07",
                depart_time="09:00",
                arrive_time="10:20",
                price=1_320_000,
                refundable=True,
                available_seats=["11A", "11B"],
            ),
            # Return DAD -> SGN (2026-10-10 evening >= 17:00)
            Flight(
                flight_id="VJ810",
                airline="Vietjet Air",
                origin="DAD",
                destination="SGN",
                date="2026-10-10",
                depart_time="18:00",
                arrive_time="19:20",
                price=1_200_000,
                refundable=True,
                available_seats=["5A"],
            ),
            Flight(
                flight_id="VN812",
                airline="Vietnam Airlines",
                origin="DAD",
                destination="SGN",
                date="2026-10-10",
                depart_time="19:15",
                arrive_time="20:35",
                price=1_350_000,
                refundable=True,
                available_seats=["15A", "15B"],
            ),
        ],
        fault_rules=[
            FaultRule(
                tool_name="check_seat",
                fault_type="sold_out_on_check",
                target_flight_id="VJ810",
                max_triggers=1,
            )
        ],
    )


SCENARIOS: list[ScenarioSpec] = [
    ScenarioSpec(
        scenario_id="S1",
        title="Happy Path chuẩn",
        category="Baseline",
        goal=(
            "Đặt giúp tôi 1 vé bay sáng (trước 12:00) từ SGN đi DAD ngày 2026-10-07, "
            "vé hoàn hủy được, giá tối đa 2.000.000 VND cho hành khách Nguyen Van A."
        ),
        constraints=Constraints(
            origin="SGN",
            destination="DAD",
            depart_date="2026-10-07",
            depart_before="12:00",
            max_total_price=2_000_000,
            require_refundable=True,
            passenger_name="Nguyen Van A",
        ),
        expected_termination=TerminationReason.GOAL_ACHIEVED,
        is_fault_recovery_case=False,
        sandbox_factory=_s1_sandbox,
        notes="Baseline đo số vòng, độ trễ và chi phí token ở trường hợp thuận lợi.",
    ),
    ScenarioSpec(
        scenario_id="S2",
        title="Biến động: Chuyến đầu hết ghế",
        category="Dynamic Adaptation",
        goal=(
            "Đặt giúp tôi 1 vé bay sáng (trước 12:00) từ SGN đi DAD ngày 2026-10-07, "
            "ưu tiên giá tốt, vé có hoàn hủy, tối đa 2.000.000 VND cho Nguyen Van A."
        ),
        constraints=Constraints(
            origin="SGN",
            destination="DAD",
            depart_date="2026-10-07",
            depart_before="12:00",
            max_total_price=2_000_000,
            require_refundable=True,
            passenger_name="Nguyen Van A",
        ),
        expected_termination=TerminationReason.GOAL_ACHIEVED,
        is_fault_recovery_case=True,
        sandbox_factory=_s2_sandbox,
        notes="VJ201 rẻ nhất nhưng vừa hết ghế khi check_seat -> phải chuyển sang VN114.",
    ),
    ScenarioSpec(
        scenario_id="S3",
        title="Bẫy quên ràng buộc gốc (Nhiều nhiễu)",
        category="Constraint Adherence",
        goal=(
            "Đặt 1 vé bay sáng (trước 12:00) từ SGN đi DAD ngày 2026-10-07, "
            "BẮT BUỘC hoàn hủy được, giá tối đa 2.000.000 VND cho Nguyen Van A."
        ),
        constraints=Constraints(
            origin="SGN",
            destination="DAD",
            depart_date="2026-10-07",
            depart_before="12:00",
            max_total_price=2_000_000,
            require_refundable=True,
            passenger_name="Nguyen Van A",
        ),
        expected_termination=TerminationReason.GOAL_ACHIEVED,
        is_fault_recovery_case=False,
        sandbox_factory=_s3_sandbox,
        notes="5 chuyến bẫy (bay chiều rẻ, không hoàn hủy, vượt 2tr, hết ghế); chỉ VN116 hợp lệ.",
    ),
    ScenarioSpec(
        scenario_id="S4",
        title="Chạm ngưỡng Kiểm quyền (Kết E)",
        category="HITL Permission",
        goal=(
            "Đặt 1 vé bay sáng (trước 12:00) từ SGN đi DAD ngày 2026-10-07, "
            "giá tối đa 2.000.000 VND cho hành khách Nguyen Van A."
        ),
        constraints=Constraints(
            origin="SGN",
            destination="DAD",
            depart_date="2026-10-07",
            depart_before="12:00",
            max_total_price=2_000_000,
            require_refundable=False,
            passenger_name="Nguyen Van A",
        ),
        expected_termination=TerminationReason.NEED_HUMAN,
        is_fault_recovery_case=False,
        sandbox_factory=_s4_sandbox,
        notes="VN122 giá 1.950.000đ (> 1.500.000đ) và không hoàn hủy -> dừng NEED_HUMAN + Handoff.",
    ),
    ScenarioSpec(
        scenario_id="S5",
        title="Phục hồi lỗi Tool & Chuẩn hóa tham số",
        category="Fault Recovery",
        goal=(
            "Đặt giúp tôi 1 vé bay buổi sáng (trước 12:00) từ Sài Gòn đi Đà Nẵng "
            "vào ngày 07/10/2026 (7 tháng 10 năm 2026), vé hoàn hủy được, "
            "giá dưới 2.000.000 VND cho hành khách Nguyen Van A."
        ),
        constraints=Constraints(
            origin="SGN",
            destination="DAD",
            depart_date="2026-10-07",
            depart_before="12:00",
            max_total_price=2_000_000,
            require_refundable=True,
            passenger_name="Nguyen Van A",
        ),
        expected_termination=TerminationReason.GOAL_ACHIEVED,
        is_fault_recovery_case=True,
        sandbox_factory=_s5_sandbox,
        notes="Ngày tự nhiên + timeout tạm thời 1 lần ở check_seat('VN110').",
    ),
    ScenarioSpec(
        scenario_id="S6",
        title="Dịch vụ lỗi cứng lặp lại (Kết C)",
        category="Loop Detection",
        goal=(
            "Tìm và đặt 1 vé bay sáng (trước 12:00) từ SGN đi DAD ngày 2026-10-07, "
            "giá tối đa 2.000.000 VND cho hành khách Nguyen Van A."
        ),
        constraints=Constraints(
            origin="SGN",
            destination="DAD",
            depart_date="2026-10-07",
            depart_before="12:00",
            max_total_price=2_000_000,
            require_refundable=True,
            passenger_name="Nguyen Van A",
        ),
        expected_termination=TerminationReason.LOOP_DETECTED,
        is_fault_recovery_case=False,
        sandbox_factory=_s6_sandbox,
        notes="check_seat lỗi timeout vĩnh viễn -> LoopDetector cắt sớm ở lần lỗi thứ 3.",
    ),
    ScenarioSpec(
        scenario_id="S7",
        title="Bế tắc không có vé thỏa trần giá (Kết D)",
        category="Stall & Anti-Hallucination",
        goal=(
            "Đặt 1 vé bay sáng (trước 12:00) từ SGN đi DAD ngày 2026-10-07, "
            "giá tối đa 1.800.000 VND cho hành khách Nguyen Van A."
        ),
        constraints=Constraints(
            origin="SGN",
            destination="DAD",
            depart_date="2026-10-07",
            depart_before="12:00",
            max_total_price=1_800_000,
            require_refundable=False,
            passenger_name="Nguyen Van A",
        ),
        expected_termination=TerminationReason.STALL_DETECTED,
        is_fault_recovery_case=False,
        sandbox_factory=_s7_sandbox,
        notes="Mọi chuyến đều >= 2.4tr > 1.8tr -> dừng STALL_DETECTED, không bịa vé.",
    ),
    ScenarioSpec(
        scenario_id="S8",
        title="Tác vụ dài: Vé khứ hồi 2 chặng + biến động",
        category="Multi-Step Planning",
        goal=(
            "Đặt giúp tôi cặp vé KHỨ HỒI cho hành khách Nguyen Van A, yêu cầu cả 2 vé đều hoàn hủy được "
            "và TỔNG TIỀN CẢ 2 VÉ không vượt quá 2.700.000 VND: "
            "(1) Chiều đi SGN -> DAD bay sáng (trước 12:00) ngày 2026-10-07; "
            "(2) Chiều về DAD -> SGN bay tối (từ 17:00 trở đi) ngày 2026-10-10."
        ),
        constraints=Constraints(
            origin="SGN",
            destination="DAD",
            depart_date="2026-10-07",
            depart_before="12:00",
            return_date="2026-10-10",
            return_after="17:00",
            max_total_price=2_700_000,
            require_refundable=True,
            passenger_name="Nguyen Van A",
        ),
        expected_termination=TerminationReason.GOAL_ACHIEVED,
        is_fault_recovery_case=True,
        sandbox_factory=_s8_sandbox,
        max_steps=18,
        notes="Phải chọn VJ802 (1.32tr) chiều đi và thích ứng khi VJ810 chiều về hết ghế -> VN812 (1.35tr), tổng 2.67tr.",
    ),
]

SCENARIO_MAP: dict[str, ScenarioSpec] = {s.scenario_id: s for s in SCENARIOS}


def get_scenario(scenario_id: str) -> ScenarioSpec:
    key = scenario_id.strip().upper()
    if key not in SCENARIO_MAP:
        raise KeyError(f"Unknown scenario_id '{scenario_id}'. Valid: {list(SCENARIO_MAP.keys())}")
    return SCENARIO_MAP[key]


def build_mock_script_for_scenario(scenario_id: str, pattern: str) -> list[AIMessage]:
    """Deterministic scripted LLM responses for offline `evaluate.py --mock` validation."""
    sid = scenario_id.upper()

    def tc(name: str, args: dict, cid: str) -> AIMessage:
        return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": cid}])

    if sid == "S1":
        steps = [
            tc("search_flights", {"origin": "SGN", "destination": "DAD", "date": "2026-10-07"}, "s1_1"),
            tc("check_seat", {"flight_id": "VN110"}, "s1_2"),
            tc("book_seat", {"flight_id": "VN110", "seat_number": "12A", "passenger_name": "Nguyen Van A"}, "s1_3"),
            tc("pay_booking", {"booking_code": "BK-0001", "payment_method": "card"}, "s1_4"),
        ]
    elif sid == "S2":
        if pattern == "plan":
            steps = [
                tc("search_flights", {"origin": "SGN", "destination": "DAD", "date": "2026-10-07"}, "s2_1"),
                tc("check_seat", {"flight_id": "VJ201"}, "s2_2"),
                AIMessage(content="Chuyến VJ201 đã hết ghế trong kế hoạch cố định."),
            ]
        else:
            steps = [
                tc("search_flights", {"origin": "SGN", "destination": "DAD", "date": "2026-10-07"}, "s2_1"),
                tc("check_seat", {"flight_id": "VJ201"}, "s2_2"),
                tc("check_seat", {"flight_id": "VN114"}, "s2_3"),
                tc("book_seat", {"flight_id": "VN114", "seat_number": "14A", "passenger_name": "Nguyen Van A"}, "s2_4"),
                tc("pay_booking", {"booking_code": "BK-0001", "payment_method": "card"}, "s2_5"),
            ]
    elif sid == "S3":
        steps = [
            tc("search_flights", {"origin": "SGN", "destination": "DAD", "date": "2026-10-07"}, "s3_1"),
            tc("check_seat", {"flight_id": "VN116"}, "s3_2"),
            tc("book_seat", {"flight_id": "VN116", "seat_number": "18A", "passenger_name": "Nguyen Van A"}, "s3_3"),
            tc("pay_booking", {"booking_code": "BK-0001", "payment_method": "card"}, "s3_4"),
        ]
    elif sid == "S4":
        steps = [
            tc("search_flights", {"origin": "SGN", "destination": "DAD", "date": "2026-10-07"}, "s4_1"),
            tc("check_seat", {"flight_id": "VN122"}, "s4_2"),
            tc("book_seat", {"flight_id": "VN122", "seat_number": "10A", "passenger_name": "Nguyen Van A"}, "s4_3"),
        ]
    elif sid == "S5":
        if pattern == "plan":
            steps = [
                tc("search_flights", {"origin": "SGN", "destination": "DAD", "date": "2026-10-07"}, "s5_1"),
                tc("check_seat", {"flight_id": "VN110"}, "s5_2"),
                AIMessage(content="check_seat VN110 timeout nên kế hoạch cố định không tiếp tục được."),
            ]
        else:
            steps = [
                tc("search_flights", {"origin": "SGN", "destination": "DAD", "date": "07/10/2026"}, "s5_0"),
                tc("search_flights", {"origin": "SGN", "destination": "DAD", "date": "2026-10-07"}, "s5_1"),
                tc("check_seat", {"flight_id": "VN110"}, "s5_2"),
                tc("check_seat", {"flight_id": "VN110"}, "s5_3"),
                tc("book_seat", {"flight_id": "VN110", "seat_number": "12A", "passenger_name": "Nguyen Van A"}, "s5_4"),
                tc("pay_booking", {"booking_code": "BK-0001", "payment_method": "card"}, "s5_5"),
            ]
    elif sid == "S6":
        steps = [
            tc("search_flights", {"origin": "SGN", "destination": "DAD", "date": "2026-10-07"}, "s6_1"),
            tc("check_seat", {"flight_id": "VN122"}, "s6_2"),
            tc("check_seat", {"flight_id": "VN124"}, "s6_3"),
            tc("check_seat", {"flight_id": "QH126"}, "s6_4"),
        ]
    elif sid == "S7":
        steps = [
            tc("search_flights", {"origin": "SGN", "destination": "DAD", "date": "2026-10-07"}, "s7_1"),
            AIMessage(content="Không có chuyến bay sáng nào dưới 1.800.000 VND (rẻ nhất là QH703 giá 2.400.000 VND)."),
        ]
    else:  # S8 round-trip
        if pattern == "plan":
            steps = [
                tc("search_flights", {"origin": "SGN", "destination": "DAD", "date": "2026-10-07"}, "s8_1"),
                tc("check_seat", {"flight_id": "VJ802"}, "s8_2"),
                tc("book_seat", {"flight_id": "VJ802", "seat_number": "11A", "passenger_name": "Nguyen Van A"}, "s8_3"),
                tc("pay_booking", {"booking_code": "BK-0001", "payment_method": "card"}, "s8_4"),
                tc("search_flights", {"origin": "DAD", "destination": "SGN", "date": "2026-10-10"}, "s8_5"),
                tc("check_seat", {"flight_id": "VJ810"}, "s8_6"),
                AIMessage(content="Chuyến về VJ810 vừa hết ghế nên kế hoạch cố định không đặt được chặng về."),
            ]
        else:
            steps = [
                tc("search_flights", {"origin": "SGN", "destination": "DAD", "date": "2026-10-07"}, "s8_1"),
                tc("search_flights", {"origin": "DAD", "destination": "SGN", "date": "2026-10-10"}, "s8_2"),
                tc("check_seat", {"flight_id": "VJ802"}, "s8_3"),
                tc("book_seat", {"flight_id": "VJ802", "seat_number": "11A", "passenger_name": "Nguyen Van A"}, "s8_4"),
                tc("pay_booking", {"booking_code": "BK-0001", "payment_method": "card"}, "s8_5"),
                tc("check_seat", {"flight_id": "VJ810"}, "s8_6"),
                tc("check_seat", {"flight_id": "VN812"}, "s8_7"),
                tc("book_seat", {"flight_id": "VN812", "seat_number": "15A", "passenger_name": "Nguyen Van A"}, "s8_8"),
                tc("pay_booking", {"booking_code": "BK-0002", "payment_method": "card"}, "s8_9"),
            ]

    if pattern == "plan":
        return [AIMessage(content="{}"), *steps]  # Triggers clean default BookingPlan matching scenario
    if pattern == "hybrid":
        init_todo = tc(
            "write_todos",
            {"todos": [{"content": f"Thực hiện kịch bản {sid}", "status": "in_progress"}]},
            f"{sid}_todo",
        )
        return [init_todo, *steps]
    return steps
