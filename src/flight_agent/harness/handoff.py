"""Harness Layer 5: Human Handoff Package (30-second decision rule, Section 03.5).

Ensures that whenever an agent pauses for approval (`NEED_HUMAN`) or stops abnormally
(`LOOP_DETECTED`, `STALL_DETECTED`, `BUDGET_EXCEEDED`), it NEVER exits silently and
always supplies the 3 mandatory sections:
1. Current state & side-effects already caused.
2. What was tried & why it failed/was rejected.
3. A concrete, specific decision question answerable in under 30 seconds.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from flight_agent.harness.constraints import Constraints
from flight_agent.harness.permissions import PermissionDecision
from flight_agent.sandbox import FlightSandbox


class HandoffPackage(BaseModel):
    """Structured 3-part handoff package for a human operator."""

    termination_reason: str
    current_state_and_side_effects: str
    attempts_and_failures: list[str] = Field(default_factory=list)
    actionable_question: str

    def is_complete(self) -> bool:
        """Verify all 3 required handoff sections are populated."""
        return bool(
            self.current_state_and_side_effects.strip()
            and self.attempts_and_failures
            and self.actionable_question.strip()
        )

    def to_markdown(self) -> str:
        attempts_md = "\n".join(f"  - {item}" for item in self.attempts_and_failures)
        return (
            f"### BÀN GIAO CHO CON NGƯỜI ({self.termination_reason})\n"
            f"1. **Trạng thái & Tác dụng phụ:** {self.current_state_and_side_effects}\n"
            f"2. **Những gì đã thử & Lý do chưa xong:**\n{attempts_md}\n"
            f"3. **Câu hỏi cần quyết định:** {self.actionable_question}"
        )


def build_handoff_package(
    *,
    termination_reason: str,
    sandbox: FlightSandbox,
    constraints: Constraints,
    permission_decision: PermissionDecision | None = None,
    extra_notes: list[str] | None = None,
) -> HandoffPackage:
    """Synthesize a crisp, 30-second HandoffPackage directly from ground-truth state."""
    progress = constraints.compute_progress(sandbox)

    # 1. Current state & side-effects
    if sandbox.bookings:
        booking_lines = []
        for b in sandbox.bookings.values():
            pay_label = f"ĐÃ thanh toán {b.amount_paid:,} VND" if b.paid else "CHƯA thanh toán"
            booking_lines.append(
                f"{b.booking_code} ({b.flight_id}, ghế {b.seat_number}, {b.status}, {pay_label})"
            )
        side_effects = (
            f"Tiến triển hiện tại: bước {progress.constraints_ratio}. "
            f"Tác dụng phụ đã tạo trong hệ thống: {'; '.join(booking_lines)}."
        )
    else:
        side_effects = (
            f"Tiến triển hiện tại: bước {progress.constraints_ratio}. "
            "Chưa có đặt chỗ (held) và chưa phát sinh giao dịch thanh toán (paid=False)."
        )

    # 2. What was tried & why it failed / escalated
    attempts: list[str] = []
    seen: set[str] = set()
    for act in sandbox.action_log:
        line = f"`{act.tool}({act.args})` -> {act.status} ({act.detail})"
        if line not in seen:
            seen.add(line)
            attempts.append(line)

    # Highlight checked flights that failed constraints or sold out
    for fid in sorted(sandbox.checked_flights):
        flight = sandbox.get_flight(fid)
        if flight is None:
            continue
        check = constraints.check_flight(flight)
        if not flight.available_seats:
            note = f"Chuyến {fid} ({flight.depart_time}, {flight.price:,} VND): đã hết ghế trống."
        elif not check.ok:
            note = f"Chuyến {fid} bị loại vì vi phạm ràng buộc: {'; '.join(check.violations)}"
        else:
            continue
        if note not in seen:
            seen.add(note)
            attempts.append(note)

    if permission_decision is not None:
        for reason in permission_decision.reasons:
            if reason not in seen:
                seen.add(reason)
                attempts.append(reason)

    for note in extra_notes or []:
        if note and note not in seen:
            seen.add(note)
            attempts.append(note)

    if not attempts:
        attempts.append("Agent dừng trước khi gọi công cụ nào hoặc chưa tìm thấy chuyến bay phù hợp.")

    # 3. Specific actionable question (answerable in <30s)
    if termination_reason == "NEED_HUMAN" and permission_decision is not None:
        fs = permission_decision.flight_summary or {}
        fid = fs.get("flight_id", "chuyến đã chọn")
        dep = fs.get("depart_time", "?")
        price = fs.get("price", 0)
        refund_txt = "có hoàn hủy" if fs.get("refundable") else "KHÔNG hoàn hủy"
        seat = permission_decision.proposed_args.get("seat_number")
        seat_txt = f", ghế {seat}" if seat else ""
        question = (
            f"Bạn có duyệt thực hiện `{permission_decision.proposed_tool}` cho chuyến {fid} "
            f"(khởi hành {dep}{seat_txt}, giá {price:,} VND, vé {refund_txt}) không? [Có / Không]"
        )
    elif termination_reason == "LOOP_DETECTED":
        question = (
            "Hệ thống phát hiện lỗi/lặp dịch vụ liên tiếp. Bạn muốn: "
            "(A) Thử lại sau khi dịch vụ ổn định, hay (B) Đổi sang ngày/hãng bay khác?"
        )
    elif termination_reason == "STALL_DETECTED":
        question = (
            f"Không tìm thấy phương án thỏa mãn đồng thời mọi ràng buộc (ngân sách tối đa "
            f"{constraints.max_total_price:,} VND). Bạn có muốn nới trần giá hoặc đổi khung giờ/ngày bay không?"
        )
    else:
        question = (
            "Phiên xử lý đã chạm giới hạn ngân sách vòng lặp. Bạn có muốn cấp thêm ngân sách để chạy tiếp "
            "hay điều chỉnh lại ràng buộc tìm vé?"
        )

    return HandoffPackage(
        termination_reason=termination_reason,
        current_state_and_side_effects=side_effects,
        attempts_and_failures=attempts,
        actionable_question=question,
    )
