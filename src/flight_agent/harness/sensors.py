"""Harness Layer 2: Computational Sensors (`is_done`) and `AnswerVerifier`.

Implements deterministic code-based completion criteria (0 tokens, exact verification)
and cross-checks final LLM answers against ground-truth `FlightSandbox` records to
catch Hallucination (Failure Mode #2).
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from flight_agent.harness.constraints import Constraints
from flight_agent.sandbox import Booking, FlightSandbox

_FLIGHT_ID_RE = re.compile(r"\b(?:VN|QH|VJ|BL|VU)\d{2,4}\b", flags=re.IGNORECASE)
_BOOKING_CODE_RE = re.compile(r"\bBK-\d{4}\b", flags=re.IGNORECASE)
_SUCCESS_CLAIM_PATTERNS = (
    "đã đặt thành công",
    "đặt vé thành công",
    "đã xác nhận",
    "đã thanh toán thành công",
    "hoàn tất đặt vé",
    "booking confirmed",
    "successfully booked",
    "done! booked",
    "ticket confirmed",
)


class DoneCheckResult(BaseModel):
    """Deterministic result from the computational `is_done()` sensor."""

    done: bool
    reason: str
    matched_bookings: list[Booking] = Field(default_factory=list)
    total_paid: int = 0
    missing_requirements: list[str] = Field(default_factory=list)


class AnswerVerificationResult(BaseModel):
    """Cross-verification result inspecting the agent's final natural-language answer."""

    ok: bool
    hallucination_detected: bool = False
    issues: list[str] = Field(default_factory=list)


def is_done(sandbox: FlightSandbox, constraints: Constraints) -> DoneCheckResult:
    """Computational sensor checking whether ground-truth sandbox state satisfies the goal.

    Conditions checked directly in code:
    1. Booking exists in `sandbox.bookings` with `status == "confirmed"` and `paid is True`.
    2. Booking attributes & linked `Flight` satisfy every rule in `constraints`.
    3. `amount_paid` matches the actual flight price (cross-check against `sandbox.flights`).
    4. For round-trip requests, both outbound and return legs are confirmed & paid.
    5. Combined `amount_paid` across matched legs is `<= constraints.max_total_price`.
    """
    valid_by_leg: dict[str, Booking] = {}
    missing: list[str] = []

    for booking in sandbox.bookings.values():
        if booking.status != "confirmed" or not booking.paid:
            continue

        flight = sandbox.get_flight(booking.flight_id)
        if flight is None:
            continue

        # Cross-verify paid amount matches actual flight price
        if booking.amount_paid != flight.price:
            continue

        check = constraints.check_booking(booking, flight=flight)
        if check.ok and check.leg is not None:
            valid_by_leg[check.leg] = booking

    if "outbound" not in valid_by_leg:
        missing.append(
            f"Chưa có vé chiều đi ({constraints.origin}->{constraints.destination} ngày {constraints.depart_date}) "
            "ở trạng thái confirmed & paid thỏa mãn ràng buộc."
        )

    if constraints.is_round_trip and "return" not in valid_by_leg:
        missing.append(
            f"Chưa có vé chiều về ({constraints.destination}->{constraints.origin} ngày {constraints.return_date}) "
            "ở trạng thái confirmed & paid thỏa mãn ràng buộc."
        )

    matched = list(valid_by_leg.values())
    total_paid = sum(b.amount_paid for b in matched)

    if not missing and total_paid > constraints.max_total_price:
        missing.append(
            f"Tổng số tiền đã thanh toán ({total_paid:,} VND) vượt ngân sách tối đa "
            f"({constraints.max_total_price:,} VND)."
        )

    if not missing:
        codes = ", ".join(b.booking_code for b in matched)
        return DoneCheckResult(
            done=True,
            reason=f"Đạt 100% tiêu chí hoàn thành (mã vé xác nhận & đã thanh toán: {codes}, tổng {total_paid:,} VND).",
            matched_bookings=matched,
            total_paid=total_paid,
            missing_requirements=[],
        )

    return DoneCheckResult(
        done=False,
        reason="Chưa đạt tiêu chí hoàn thành: " + " | ".join(missing),
        matched_bookings=matched,
        total_paid=total_paid,
        missing_requirements=missing,
    )


class AnswerVerifier:
    """Cross-checks numbers, booking IDs, and flight IDs in final text against `FlightSandbox`."""

    @staticmethod
    def verify(
        final_text: str,
        sandbox: FlightSandbox,
        constraints: Constraints,
    ) -> AnswerVerificationResult:
        text = (final_text or "").strip()
        if not text:
            return AnswerVerificationResult(ok=True, hallucination_detected=False, issues=[])

        issues: list[str] = []
        done_res = is_done(sandbox, constraints)

        # 1. Check any booking codes mentioned exist in ground-truth sandbox
        mentioned_codes = {m.upper() for m in _BOOKING_CODE_RE.findall(text)}
        for code in sorted(mentioned_codes):
            if code not in sandbox.bookings:
                issues.append(
                    f"Hallucination mã đặt chỗ: câu trả lời nhắc tới '{code}' nhưng mã này không tồn tại trong hệ thống."
                )

        # 2. Check any flight IDs mentioned actually exist in sandbox
        mentioned_flights = {m.upper() for m in _FLIGHT_ID_RE.findall(text)}
        for fid in sorted(mentioned_flights):
            if fid not in sandbox.flights:
                issues.append(
                    f"Hallucination mã chuyến bay: câu trả lời nhắc tới '{fid}' nhưng chuyến bay này không tồn tại."
                )

        # 3. Check false completion claim when `is_done()` is False
        lowered = text.lower()
        claims_success = any(pat in lowered for pat in _SUCCESS_CLAIM_PATTERNS)
        if claims_success and not done_res.done:
            issues.append(
                "Hallucination trạng thái hoàn thành: Agent tuyên bố đã đặt/xác nhận vé thành công "
                f"nhưng kiểm chứng bằng code is_done() thất bại ({done_res.reason})."
            )

        return AnswerVerificationResult(
            ok=len(issues) == 0,
            hallucination_detected=len(issues) > 0,
            issues=issues,
        )
