"""Harness Layer 1: Constraints as structured data (defense against Failure Mode #3).

Stores original user booking requirements in an immutable Pydantic structure so the
harness can verify candidate flights, bookings, and objective task progress in code
regardless of conversation history length.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from flight_agent.sandbox import Booking, Flight, FlightSandbox


class ConstraintCheckResult(BaseModel):
    """Structured result of checking a flight or booking set against `Constraints`."""

    ok: bool
    leg: Literal["outbound", "return", "all"] | None = None
    satisfied: list[str] = Field(default_factory=list)
    violations: list[str] = Field(default_factory=list)


class ProgressSnapshot(BaseModel):
    """Objective progress metric fed into `LoopDetector` to detect stalls."""

    stage: int  # 0=init, 1=searched, 2=valid_candidate_checked, 3=held, 4=confirmed_paid
    legs_searched: int = 0
    valid_flights_checked: int = 0
    valid_bookings_held: int = 0
    valid_bookings_paid: int = 0
    constraints_ratio: str = "0/0"

    @property
    def key(self) -> tuple[int, int, int, int, int]:
        """Hashable progress tuple; if unchanged for `stall_n` steps -> STALL."""
        return (
            self.stage,
            self.legs_searched,
            self.valid_flights_checked,
            self.valid_bookings_held,
            self.valid_bookings_paid,
        )


class Constraints(BaseModel):
    """Immutable structured booking constraints for one-way or round-trip requests."""

    origin: str
    destination: str
    depart_date: str  # YYYY-MM-DD
    depart_before: str | None = None  # HH:MM (strictly before, e.g., "12:00")
    depart_after: str | None = None  # HH:MM (at or after, e.g., "06:00")

    # Optional return leg (for round-trip tasks like Scenario S8)
    return_date: str | None = None
    return_after: str | None = None
    return_before: str | None = None

    max_total_price: int
    require_refundable: bool = False
    passenger_name: str = "Nguyen Van A"

    @property
    def is_round_trip(self) -> bool:
        return self.return_date is not None

    @property
    def required_legs(self) -> int:
        return 2 if self.is_round_trip else 1

    def infer_leg(self, origin: str, destination: str, date: str) -> Literal["outbound", "return"] | None:
        o, d = origin.upper(), destination.upper()
        if o == self.origin.upper() and d == self.destination.upper() and date == self.depart_date:
            return "outbound"
        if (
            self.is_round_trip
            and o == self.destination.upper()
            and d == self.origin.upper()
            and date == self.return_date
        ):
            return "return"
        return None

    def check_flight(
        self,
        flight: Flight,
        *,
        leg: Literal["outbound", "return"] | None = None,
    ) -> ConstraintCheckResult:
        """Validate a single `Flight` against the stored constraints."""
        inferred = leg or self.infer_leg(flight.origin, flight.destination, flight.date)
        satisfied: list[str] = []
        violations: list[str] = []

        if inferred == "return" and self.is_round_trip:
            exp_origin, exp_dest, exp_date = self.destination.upper(), self.origin.upper(), self.return_date
            time_after, time_before = self.return_after, self.return_before
            active_leg: Literal["outbound", "return"] = "return"
        else:
            exp_origin, exp_dest, exp_date = self.origin.upper(), self.destination.upper(), self.depart_date
            time_after, time_before = self.depart_after, self.depart_before
            active_leg = "outbound"

        # 1. Route check
        if flight.origin.upper() == exp_origin and flight.destination.upper() == exp_dest:
            satisfied.append(f"route={exp_origin}->{exp_dest}")
        else:
            violations.append(
                f"Sai tuyến bay: chuyến {flight.flight_id} bay {flight.origin}->{flight.destination}, "
                f"yêu cầu {exp_origin}->{exp_dest}."
            )

        # 2. Date check
        if flight.date == exp_date:
            satisfied.append(f"date={exp_date}")
        else:
            violations.append(
                f"Sai ngày bay: chuyến {flight.flight_id} bay ngày {flight.date}, yêu cầu {exp_date}."
            )

        # 3. Departure time window check
        if time_before is not None:
            if flight.depart_time < time_before:
                satisfied.append(f"depart_time<{time_before}")
            else:
                violations.append(
                    f"Sai khung giờ: chuyến {flight.flight_id} khởi hành {flight.depart_time}, "
                    f"yêu cầu trước {time_before}."
                )
        if time_after is not None:
            if flight.depart_time >= time_after:
                satisfied.append(f"depart_time>={time_after}")
            else:
                violations.append(
                    f"Sai khung giờ: chuyến {flight.flight_id} khởi hành {flight.depart_time}, "
                    f"yêu cầu từ {time_after} trở đi."
                )

        # 4. Individual price ceiling check
        if flight.price <= self.max_total_price:
            satisfied.append(f"price<={self.max_total_price:,}")
        else:
            violations.append(
                f"Vượt trần ngân sách: chuyến {flight.flight_id} giá {flight.price:,} VND "
                f"(tối đa {self.max_total_price:,} VND)."
            )

        # 5. Refundability check
        if self.require_refundable:
            if flight.refundable:
                satisfied.append("refundable=True")
            else:
                violations.append(
                    f"Sai điều kiện hoàn hủy: chuyến {flight.flight_id} là vé không hoàn hủy, "
                    f"yêu cầu vé được hoàn hủy."
                )

        return ConstraintCheckResult(
            ok=len(violations) == 0,
            leg=active_leg,
            satisfied=satisfied,
            violations=violations,
        )

    def check_booking(self, booking: Booking, flight: Flight | None = None) -> ConstraintCheckResult:
        """Validate a `Booking` against stored constraints."""
        target_flight = flight or Flight(
            flight_id=booking.flight_id,
            airline="",
            origin=booking.origin,
            destination=booking.destination,
            date=booking.date,
            depart_time=booking.depart_time,
            arrive_time="",
            price=booking.price,
            refundable=booking.refundable,
            available_seats=[],
        )
        res = self.check_flight(target_flight)
        if booking.passenger_name.strip().lower() != self.passenger_name.strip().lower():
            res.violations.append(
                f"Sai tên hành khách: booking ghi '{booking.passenger_name}', yêu cầu '{self.passenger_name}'."
            )
            res.ok = False
        else:
            res.satisfied.append(f"passenger={self.passenger_name}")
        return res

    def compute_progress(self, sandbox: FlightSandbox) -> ProgressSnapshot:
        """Measure objective booking funnel progress inside `sandbox`."""
        legs_searched = 0
        if (self.origin.upper(), self.destination.upper(), self.depart_date) in sandbox.searched_routes:
            legs_searched += 1
        if (
            self.is_round_trip
            and (self.destination.upper(), self.origin.upper(), self.return_date) in sandbox.searched_routes
        ):
            legs_searched += 1

        valid_checked_legs: set[str] = set()
        for fid in sandbox.checked_flights:
            flight = sandbox.get_flight(fid)
            if flight is None:
                continue
            check = self.check_flight(flight)
            if check.ok and len(flight.available_seats) > 0 and check.leg is not None:
                valid_checked_legs.add(check.leg)

        held_legs: set[str] = set()
        paid_legs: set[str] = set()
        paid_total = 0

        for booking in sandbox.bookings.values():
            if booking.status == "cancelled":
                continue
            flight = sandbox.get_flight(booking.flight_id)
            check = self.check_booking(booking, flight=flight)
            if not check.ok or check.leg is None:
                continue
            held_legs.add(check.leg)
            if booking.status == "confirmed" and booking.paid:
                paid_legs.add(check.leg)
                paid_total += booking.amount_paid

        total_budget_ok = paid_total <= self.max_total_price

        if len(paid_legs) >= self.required_legs and total_budget_ok:
            stage = 4
        elif len(held_legs) > 0:
            stage = 3
        elif len(valid_checked_legs) > 0:
            stage = 2
        elif legs_searched > 0:
            stage = 1
        else:
            stage = 0

        return ProgressSnapshot(
            stage=stage,
            legs_searched=legs_searched,
            valid_flights_checked=len(valid_checked_legs),
            valid_bookings_held=len(held_legs),
            valid_bookings_paid=len(paid_legs) if total_budget_ok else 0,
            constraints_ratio=f"{stage}/4",
        )

    def to_prompt_summary(self) -> str:
        """Render concise constraint checklist for system prompts or handoff reports."""
        parts = [
            f"- Tuyến đi: {self.origin.upper()} -> {self.destination.upper()} ngày {self.depart_date}",
        ]
        if self.depart_before:
            parts.append(f"- Giờ khởi hành chiều đi: trước {self.depart_before}")
        if self.depart_after:
            parts.append(f"- Giờ khởi hành chiều đi: từ {self.depart_after} trở đi")
        if self.is_round_trip:
            parts.append(
                f"- Tuyến về (khứ hồi): {self.destination.upper()} -> {self.origin.upper()} ngày {self.return_date}"
            )
            if self.return_after:
                parts.append(f"- Giờ khởi hành chiều về: từ {self.return_after} trở đi")
            if self.return_before:
                parts.append(f"- Giờ khởi hành chiều về: trước {self.return_before}")
        parts.append(f"- Tổng ngân sách tối đa: {self.max_total_price:,} VND")
        if self.require_refundable:
            parts.append("- Điều kiện vé: BẮT BUỘC hoàn hủy được (refundable=True)")
        parts.append(f"- Hành khách: {self.passenger_name}")
        return "\n".join(parts)
