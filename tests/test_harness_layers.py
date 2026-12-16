"""Unit tests for Phase 2: All 5 Harness layers & strict 5-step Checklist priority order."""

from __future__ import annotations

from flight_agent.config import TokenUsage
from flight_agent.harness import (
    AnswerVerifier,
    BudgetLimits,
    BudgetTracker,
    Constraints,
    FlightHarness,
    InteractiveCLIApprover,
    LoopDetector,
    PermissionGate,
    PermissionPolicy,
    PolicyApprover,
    TerminationReason,
    is_done,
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


def test_layer1_constraints_block_forgotten_requirements_and_track_progress() -> None:
    sandbox = create_default_sandbox()
    constraints = _morning_constraints(require_refundable=True)

    # VN110: morning, 1.35M, refundable -> OK
    assert constraints.check_flight(sandbox.flights["VN110"]).ok is True
    # QH118: afternoon 15:40 (cheaper trap - Failure Mode #3) -> VIOLATION
    qh_check = constraints.check_flight(sandbox.flights["QH118"])
    assert qh_check.ok is False
    assert any("khung giờ" in v for v in qh_check.violations)
    # VN122: non-refundable -> VIOLATION when require_refundable=True
    vn122_check = constraints.check_flight(sandbox.flights["VN122"])
    assert vn122_check.ok is False
    assert any("hoàn hủy" in v for v in vn122_check.violations)

    # Objective progress moves strictly 0 -> 1 -> 2 -> 3 -> 4
    assert constraints.compute_progress(sandbox).stage == 0
    sandbox.search_flights("SGN", "DAD", "2026-10-07")
    assert constraints.compute_progress(sandbox).stage == 1
    sandbox.check_seat("VN110")
    assert constraints.compute_progress(sandbox).stage == 2
    booked = sandbox.book_seat("VN110", "12A", "Nguyen Van A")
    assert constraints.compute_progress(sandbox).stage == 3
    sandbox.pay_booking(booked["booking"]["booking_code"], "card")
    assert constraints.compute_progress(sandbox).stage == 4


def test_layer2_computational_sensor_and_hallucination_verifier() -> None:
    sandbox = create_default_sandbox()
    constraints = _morning_constraints()

    # Before booking -> is_done is False
    assert is_done(sandbox, constraints).done is False

    # Agent hallucinates booking VN999 & BK-9999 without calling tools (Failure Mode #2)
    fake_answer = "Done! Booked VN999 (mã đặt chỗ BK-9999), ghế 5C, giá 1.200.000 VND. Đã đặt thành công!"
    ver = AnswerVerifier.verify(fake_answer, sandbox, constraints)
    assert ver.ok is False
    assert ver.hallucination_detected is True
    assert len(ver.issues) == 3  # fake booking code, fake flight id, false completion claim

    # Held but unpaid is STILL not done
    held = sandbox.book_seat("VN110", "12A", "Nguyen Van A")
    code = held["booking"]["booking_code"]
    assert is_done(sandbox, constraints).done is False

    # Paid & confirmed -> is_done is True and truthful answer passes AnswerVerifier
    sandbox.pay_booking(code, "card")
    done_res = is_done(sandbox, constraints)
    assert done_res.done is True
    assert done_res.total_paid == 1_350_000

    truthful_answer = f"Đã đặt thành công chuyến VN110, mã đặt chỗ {code}, ghế 12A, tổng 1.350.000 VND."
    ver_ok = AnswerVerifier.verify(truthful_answer, sandbox, constraints)
    assert ver_ok.ok is True
    assert ver_ok.hallucination_detected is False


def test_layer3_permission_gate_denies_constraint_violation_and_escalates_ket_e() -> None:
    sandbox = create_default_sandbox()
    constraints = _morning_constraints()
    gate = PermissionGate(
        policy=PermissionPolicy(auto_approve_max_price=1_500_000, require_approval_for_non_refundable=True),
        approver=PolicyApprover(mode="stop_for_human"),
    )

    # Read tools always ALLOW
    assert gate.check("search_flights", {"origin": "SGN"}, sandbox, constraints).status == "ALLOW"

    # Cheap afternoon trap QH118 violates morning constraint -> DENY before side-effect
    deny_res = gate.check(
        "book_seat",
        {"flight_id": "QH118", "seat_number": "8A", "passenger_name": "Nguyen Van A"},
        sandbox,
        constraints,
    )
    assert deny_res.status == "DENY"
    assert any("khung giờ" in r for r in deny_res.reasons)

    # Kết E: VN122 is 1.95M (> 1.5M) AND non-refundable -> NEED_HUMAN
    ket_e = gate.check(
        "book_seat",
        {"flight_id": "VN122", "seat_number": "10A", "passenger_name": "Nguyen Van A"},
        sandbox,
        constraints,
    )
    assert ket_e.status == "NEED_HUMAN"
    assert len(ket_e.reasons) == 2

    # InteractiveCLIApprover approves when user types 'y' and remembers flight approval
    cli_gate = PermissionGate(approver=InteractiveCLIApprover(input_fn=lambda _: "y"))
    first_ok = cli_gate.check(
        "book_seat",
        {"flight_id": "VN122", "seat_number": "10A", "passenger_name": "Nguyen Van A"},
        sandbox,
        constraints,
    )
    assert first_ok.status == "ALLOW"


def test_layer4_loop_detector_allows_one_transient_retry_and_catches_3x_timeout_and_stall() -> None:
    detector = LoopDetector(window=6, repeat_k=2, error_repeat_k=3, stall_n=3)

    # 1 transient timeout followed by success -> NO LOOP (supports Scenario S5)
    assert (
        detector.check("check_seat", {"flight_id": "VN110"}, {"status": "error", "error": "timeout"}, (1,))
        .signal
        is None
    )
    assert (
        detector.check("check_seat", {"flight_id": "VN110"}, {"status": "ok"}, (2,))
        .signal
        is None
    )

    # Calling identical successful action twice in window -> LOOP
    dup = detector.check("check_seat", {"flight_id": "VN110"}, {"status": "ok"}, (2,))
    assert dup.signal == "LOOP"
    assert dup.reason_code == "duplicate_action"

    # Kết C: 3 consecutive timeout errors -> LOOP
    detector.reset()
    assert (
        detector.check("check_seat", {"flight_id": "VN122"}, {"status": "error", "error": "timeout"}, (1,))
        .signal
        is None
    )
    assert (
        detector.check("check_seat", {"flight_id": "VN122"}, {"status": "error", "error": "timeout"}, (1,))
        .signal
        is None
    )
    third = detector.check("check_seat", {"flight_id": "VN122"}, {"status": "error", "error": "timeout"}, (1,))
    assert third.signal == "LOOP"
    assert third.reason_code == "repeated_error_observation"

    # Kết D: Distinct non-error actions with stagnant progress for stall_n=3 steps -> STALL
    detector.reset()
    assert detector.check("check_seat", {"flight_id": "F1"}, {"status": "ok"}, (1, 1, 0, 0, 0)).signal is None
    assert detector.check("check_seat", {"flight_id": "F2"}, {"status": "ok"}, (1, 1, 0, 0, 0)).signal is None
    assert detector.check("check_seat", {"flight_id": "F3"}, {"status": "ok"}, (1, 1, 0, 0, 0)).signal is None
    stalled = detector.check("check_seat", {"flight_id": "F4"}, {"status": "ok"}, (1, 1, 0, 0, 0))
    assert stalled.signal == "STALL"


def test_checklist_strict_priority_order_all_five_terminations() -> None:
    # 1. Kết A: GOAL_ACHIEVED (normal)
    sb_a = create_default_sandbox()
    h_a = FlightHarness(sb_a, _morning_constraints())
    res_book = sb_a.book_seat("VN110", "12A", "Nguyen Van A")
    code = res_book["booking"]["booking_code"]
    assert h_a.after_tool("book_seat", {"flight_id": "VN110"}, res_book) is None
    res_pay = sb_a.pay_booking(code, "card")
    term_a = h_a.after_tool("pay_booking", {"booking_code": code}, res_pay)
    assert term_a == TerminationReason.GOAL_ACHIEVED
    final_a = h_a.finalize(agent_name="test", final_answer=f"Đã đặt thành công VN110 mã {code}.")
    assert final_a.is_normal_exit is True
    assert final_a.verified_done is True

    # 2. Kết E: NEED_HUMAN (normal) with complete 3-part HandoffPackage
    sb_e = create_default_sandbox()
    h_e = FlightHarness(sb_e, _morning_constraints())
    sb_e.search_flights("SGN", "DAD", "2026-10-07")
    verdict_e = h_e.before_tool(
        "book_seat",
        {"flight_id": "VN122", "seat_number": "10A", "passenger_name": "Nguyen Van A"},
    )
    assert verdict_e.action == "STOP_NEED_HUMAN"
    final_e = h_e.finalize(agent_name="test", final_answer="Chờ người duyệt.")
    assert final_e.termination_reason == TerminationReason.NEED_HUMAN
    assert final_e.is_normal_exit is True
    assert final_e.handoff is not None and final_e.handoff.is_complete()
    assert "VN122" in final_e.handoff.actionable_question

    # 3. Priority Rule: LOOP_DETECTED MUST beat BUDGET_EXCEEDED even when max_steps is hit on same step!
    sb_c = FlightSandbox(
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
    h_c = FlightHarness(
        sb_c,
        _morning_constraints(),
        loop_detector=LoopDetector(error_repeat_k=3),
        budget_limits=BudgetLimits(max_steps=3),
    )
    term_c = None
    for _ in range(3):
        h_c.on_model_response(
            usage=TokenUsage(input_tokens=200, output_tokens=30, total_tokens=230),
            reasoning=None,
            visible_text="",
            has_tool_calls=True,
        )
        obs = sb_c.check_seat("VN122")
        term_c = h_c.after_tool("check_seat", {"flight_id": "VN122"}, obs)
    # On step 3 BOTH budget (3/3) and loop (3x timeout) are reached -> LOOP MUST WIN!
    assert term_c == TerminationReason.LOOP_DETECTED
    final_c = h_c.finalize(agent_name="test", final_answer="")
    assert final_c.is_normal_exit is False
    assert final_c.handoff is not None and final_c.handoff.is_complete()

    # 4. Kết B: BUDGET_EXCEEDED triggers only when no Goal / Loop / Stall occurred
    fake_time = {"now": 0.0}
    sb_b = create_default_sandbox()
    tracker = BudgetTracker(
        limits=BudgetLimits(max_steps=12, max_tokens=500),
        clock_fn=lambda: fake_time["now"],
    )
    h_b = FlightHarness(sb_b, _morning_constraints(), budget_tracker=tracker)
    h_b.on_model_response(
        usage=TokenUsage(input_tokens=450, output_tokens=100, total_tokens=550),
        reasoning=None,
        visible_text="",
        has_tool_calls=True,
    )
    obs_b = sb_b.search_flights("SGN", "DAD", "2026-10-07")
    term_b = h_b.after_tool(
        "search_flights",
        {"origin": "SGN", "destination": "DAD", "date": "2026-10-07"},
        obs_b,
    )
    assert term_b == TerminationReason.BUDGET_EXCEEDED
    assert len(tracker.token_curve) == 1


def test_round_trip_total_budget_sensor_and_model_hallucination_pushback() -> None:
    sandbox = create_default_sandbox()
    rt_constraints = Constraints(
        origin="SGN",
        destination="DAD",
        depart_date="2026-10-07",
        depart_before="12:00",
        return_date="2026-10-10",
        return_after="17:00",
        max_total_price=2_700_000,
        require_refundable=True,
        passenger_name="Nguyen Van A",
    )

    # Model hallucinates completion before booking -> Harness pushes back once
    harness = FlightHarness(sandbox, rt_constraints)
    verdict = harness.on_model_response(
        usage=TokenUsage(input_tokens=100, output_tokens=50, total_tokens=150),
        reasoning=None,
        visible_text="Đã đặt thành công vé khứ hồi VN999 mã BK-9999!",
        has_tool_calls=False,
    )
    assert verdict.action == "FEEDBACK_AND_CONTINUE"
    assert verdict.feedback_message is not None and "CẢNH BÁO TỪ HARNESS" in verdict.feedback_message

    # Book & pay outbound VN110 (1.35M) -> NOT done yet (missing return leg)
    b1 = sandbox.book_seat("VN110", "12A", "Nguyen Van A")["booking"]["booking_code"]
    sandbox.pay_booking(b1, "card")
    assert is_done(sandbox, rt_constraints).done is False

    # Book & pay return VN125 (1.28M) -> Total 2.63M <= 2.70M -> DONE!
    b2 = sandbox.book_seat("VN125", "15A", "Nguyen Van A")["booking"]["booking_code"]
    sandbox.pay_booking(b2, "card")
    done_rt = is_done(sandbox, rt_constraints)
    assert done_rt.done is True
    assert done_rt.total_paid == 2_630_000
