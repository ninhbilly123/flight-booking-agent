"""Harness Layer 3: Pre-tool Permission Gate & Human-in-the-Loop (HITL) control.

Runs at Checklist #1 (BEFORE executing any side-effecting tool):
1. Enforces `Constraints` so the agent cannot book/pay a flight that violates user rules
   (blocking Failure Mode #3 before any side-effect occurs).
2. Checks financial & refund authority limits (`auto_approve_max_price=1_500_000 VND`,
   non-refundable tickets) and triggers `NEED_HUMAN` (Kết E) or interactive CLI approval.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from flight_agent.harness.constraints import Constraints
from flight_agent.sandbox import Flight, FlightSandbox
from flight_agent.tools import TOOL_RISK_LEVELS


class PermissionPolicy(BaseModel):
    """Authority boundaries for autonomous booking actions."""

    auto_approve_max_price: int = 1_500_000  # VND (matches Kết E in lecture)
    require_approval_for_non_refundable: bool = True
    guarded_tools: set[str] = Field(default_factory=lambda: {"book_seat", "pay_booking"})


class PermissionDecision(BaseModel):
    """Outcome of evaluating a proposed tool call through `PermissionGate`."""

    status: Literal["ALLOW", "DENY", "NEED_HUMAN"]
    reasons: list[str] = Field(default_factory=list)
    proposed_tool: str
    proposed_args: dict[str, Any] = Field(default_factory=dict)
    flight_summary: dict[str, Any] | None = None


class HumanApprover(Protocol):
    """Interface for resolving actions that exceed autonomous authority."""

    def review(self, decision: PermissionDecision) -> Literal["ALLOW", "DENY", "NEED_HUMAN"]:
        ...


class PolicyApprover:
    """Deterministic approver for automated benchmarks and unit tests.

    Modes:
    - `stop_for_human`: Stops loop cleanly with `NEED_HUMAN` and generates HandoffPackage (Kết E).
    - `auto_approve`: Simulates human approving the escalated request.
    - `auto_reject`: Simulates human rejecting the escalated request.
    """

    def __init__(
        self,
        mode: Literal["stop_for_human", "auto_approve", "auto_reject"] = "stop_for_human",
    ) -> None:
        self.mode = mode

    def review(self, decision: PermissionDecision) -> Literal["ALLOW", "DENY", "NEED_HUMAN"]:
        if self.mode == "auto_approve":
            return "ALLOW"
        if self.mode == "auto_reject":
            return "DENY"
        return "NEED_HUMAN"


class InteractiveCLIApprover:
    """Interactive terminal approver for live human-in-the-loop demos."""

    def __init__(self, input_fn: Callable[[str], str] = input) -> None:
        self._input = input_fn

    def review(self, decision: PermissionDecision) -> Literal["ALLOW", "DENY", "NEED_HUMAN"]:
        print("\n" + "=" * 68)
        print("[KIỂM QUYỀN / HUMAN-IN-THE-LOOP] Hành động vượt quyền tự quyết:")
        print(f"  Tool : {decision.proposed_tool}({decision.proposed_args})")
        if decision.flight_summary:
            fs = decision.flight_summary
            print(
                f"  Chuyến: {fs.get('flight_id')} ({fs.get('origin')}->{fs.get('destination')} "
                f"{fs.get('date')} {fs.get('depart_time')}) | Giá: {fs.get('price', 0):,} VND | "
                f"Hoàn hủy: {'Có' if fs.get('refundable') else 'Không'}"
            )
        for r in decision.reasons:
            print(f"  Lý do : {r}")
        print("=" * 68)
        answer = self._input("Bạn có duyệt thực hiện hành động này không? [y/N]: ").strip().lower()
        return "ALLOW" if answer in {"y", "yes", "co", "có"} else "DENY"


class PermissionGate:
    """Pre-execution gate enforcing Constraints and Human-in-the-Loop risk thresholds."""

    def __init__(
        self,
        policy: PermissionPolicy | None = None,
        approver: HumanApprover | None = None,
    ) -> None:
        self.policy = policy or PermissionPolicy()
        self.approver: HumanApprover = approver or PolicyApprover(mode="stop_for_human")
        self._approved_flights: set[str] = set()

    def reset(self) -> None:
        self._approved_flights.clear()

    @staticmethod
    def _resolve_target_flight(
        tool_name: str,
        args: dict[str, Any],
        sandbox: FlightSandbox,
    ) -> Flight | None:
        if tool_name == "book_seat":
            fid = str(args.get("flight_id", "")).strip().upper()
            return sandbox.get_flight(fid)
        if tool_name == "pay_booking":
            code = str(args.get("booking_code", "")).strip().upper()
            booking = sandbox.bookings.get(code)
            if booking is not None:
                return sandbox.get_flight(booking.flight_id)
        return None

    def check(
        self,
        tool_name: str,
        args: dict[str, Any],
        sandbox: FlightSandbox,
        constraints: Constraints,
    ) -> PermissionDecision:
        """Evaluate whether a tool call can execute autonomously, be denied, or pause for human."""
        risk = TOOL_RISK_LEVELS.get(tool_name, "READ")
        if risk == "READ" or tool_name not in self.policy.guarded_tools:
            return PermissionDecision(
                status="ALLOW",
                proposed_tool=tool_name,
                proposed_args=dict(args),
            )

        flight = self._resolve_target_flight(tool_name, args, sandbox)
        if flight is None:
            # Let the tool itself return a clean structured error (`flight_not_found` / `booking_not_found`)
            return PermissionDecision(
                status="ALLOW",
                proposed_tool=tool_name,
                proposed_args=dict(args),
            )

        flight_summary = {
            "flight_id": flight.flight_id,
            "airline": flight.airline,
            "origin": flight.origin,
            "destination": flight.destination,
            "date": flight.date,
            "depart_time": flight.depart_time,
            "price": flight.price,
            "refundable": flight.refundable,
        }

        # 1. Hard Constraint Guard (blocks Failure Mode #3 before side-effects)
        check_res = constraints.check_flight(flight)
        violations = list(check_res.violations)

        # Cumulative budget check for multi-leg bookings (e.g., round-trip Scenario S8)
        if tool_name == "book_seat":
            committed_other_legs = sum(
                b.price
                for b in sandbox.bookings.values()
                if b.status != "cancelled" and b.flight_id != flight.flight_id
            )
            if committed_other_legs + flight.price > constraints.max_total_price:
                violations.append(
                    f"Tổng chi phí sau khi đặt {flight.flight_id} sẽ là "
                    f"{committed_other_legs + flight.price:,} VND, vượt ngân sách tối đa "
                    f"{constraints.max_total_price:,} VND."
                )

        if violations:
            return PermissionDecision(
                status="DENY",
                reasons=violations,
                proposed_tool=tool_name,
                proposed_args=dict(args),
                flight_summary=flight_summary,
            )

        # 2. Authority / Risk Escalation Check (Kết E: price > limit OR non-refundable)
        escalation_reasons: list[str] = []
        if flight.price > self.policy.auto_approve_max_price:
            escalation_reasons.append(
                f"Giá vé {flight.price:,} VND vượt hạn mức tự động duyệt "
                f"({self.policy.auto_approve_max_price:,} VND)."
            )
        if self.policy.require_approval_for_non_refundable and not flight.refundable:
            escalation_reasons.append(
                f"Chuyến {flight.flight_id} là vé không hoàn hủy (refundable=False), cần người dùng xác nhận."
            )

        if escalation_reasons and flight.flight_id not in self._approved_flights:
            pending = PermissionDecision(
                status="NEED_HUMAN",
                reasons=escalation_reasons,
                proposed_tool=tool_name,
                proposed_args=dict(args),
                flight_summary=flight_summary,
            )
            verdict = self.approver.review(pending)
            if verdict == "ALLOW":
                self._approved_flights.add(flight.flight_id)
                return PermissionDecision(
                    status="ALLOW",
                    reasons=["Đã được người dùng phê duyệt."] + escalation_reasons,
                    proposed_tool=tool_name,
                    proposed_args=dict(args),
                    flight_summary=flight_summary,
                )
            return PermissionDecision(
                status=verdict,
                reasons=escalation_reasons,
                proposed_tool=tool_name,
                proposed_args=dict(args),
                flight_summary=flight_summary,
            )

        return PermissionDecision(
            status="ALLOW",
            proposed_tool=tool_name,
            proposed_args=dict(args),
            flight_summary=flight_summary,
        )
