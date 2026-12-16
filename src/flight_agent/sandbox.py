"""Stateful in-memory Flight Booking Sandbox with Fault Injection.

Designed for BTVN#3 to:
- Return clean structured JSON payloads (`status: ok | invalid_param | error` + `hint`),
  directly addressing Failure Modes #1 and #4 from the lecture.
- Track real booking side-effects (`held` -> `confirmed`, `paid: bool`) so computational
  sensors (`is_done()`) and handoff generators inspect ground-truth state rather than LLM text.
- Inject deterministic faults (transient/hard timeouts, sudden seat sell-out) for evaluation.
"""

from __future__ import annotations

import copy
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

KNOWN_AIRPORTS: dict[str, str] = {
    "SGN": "TP. Hồ Chí Minh (Tân Sơn Nhất)",
    "DAD": "Đà Nẵng",
    "HAN": "Hà Nội (Nội Bài)",
    "CXR": "Nha Trang (Cam Ranh)",
    "PQC": "Phú Quốc",
    "HUI": "Huế (Phú Bài)",
    "VCA": "Cần Thơ",
    "DLI": "Đà Lạt (Liên Khương)",
}

VALID_PAYMENT_METHODS = {"card", "bank_transfer", "e_wallet"}


class Flight(BaseModel):
    """A flight record stored in the sandbox."""

    flight_id: str
    airline: str
    origin: str
    destination: str
    date: str  # YYYY-MM-DD
    depart_time: str  # HH:MM (24h)
    arrive_time: str  # HH:MM (24h)
    price: int  # VND
    refundable: bool = True
    available_seats: list[str] = Field(default_factory=list)


class Booking(BaseModel):
    """A booking record representing real side-effects in the sandbox."""

    booking_code: str
    flight_id: str
    origin: str
    destination: str
    date: str
    depart_time: str
    seat_number: str
    passenger_name: str
    price: int
    refundable: bool
    status: Literal["held", "confirmed", "cancelled"] = "held"
    paid: bool = False
    amount_paid: int = 0
    payment_method: str | None = None


class FaultRule(BaseModel):
    """Configurable fault injection rule for testing resilience and loop detection.

    Attributes:
        tool_name: Target tool (`search_flights`, `check_seat`, `book_seat`, `pay_booking`).
        fault_type:
            - `timeout`: Returns a structured service timeout error.
            - `sold_out_on_check`: Clears seats of `target_flight_id` upon `check_seat`,
              simulating a flight selling out between search and seat check.
        target_flight_id: Optional filter matching a specific flight_id (None matches any).
        max_triggers: Maximum times this fault fires (`None` = fires every time permanently).
    """

    tool_name: Literal["search_flights", "check_seat", "book_seat", "pay_booking"]
    fault_type: Literal["timeout", "sold_out_on_check"]
    target_flight_id: str | None = None
    max_triggers: int | None = None


class SandboxAction(BaseModel):
    """Audit log entry recorded by the sandbox for every tool execution."""

    tool: str
    args: dict[str, Any]
    status: str
    detail: str = ""


class FlightSandbox:
    """In-memory stateful environment backing all flight booking mockup tools."""

    def __init__(
        self,
        flights: list[Flight],
        fault_rules: list[FaultRule] | None = None,
    ) -> None:
        self._initial_flights: list[Flight] = [f.model_copy(deep=True) for f in flights]
        self._initial_fault_rules: list[FaultRule] = [
            r.model_copy(deep=True) for r in (fault_rules or [])
        ]
        self.flights: dict[str, Flight] = {}
        self.bookings: dict[str, Booking] = {}
        self.fault_rules: list[FaultRule] = []
        self._fault_trigger_counts: dict[int, int] = {}
        self._booking_seq: int = 0
        self.action_log: list[SandboxAction] = []
        self.searched_routes: set[tuple[str, str, str]] = set()
        self.checked_flights: set[str] = set()
        self.reset()

    def reset(self) -> None:
        """Restore flights, bookings, fault counters, and audit logs to initial state."""
        self.flights = {
            f.flight_id.upper(): f.model_copy(deep=True) for f in self._initial_flights
        }
        self.bookings = {}
        self.fault_rules = [r.model_copy(deep=True) for r in self._initial_fault_rules]
        self._fault_trigger_counts = {}
        self._booking_seq = 0
        self.action_log = []
        self.searched_routes = set()
        self.checked_flights = set()

    def _record(self, tool: str, args: dict[str, Any], status: str, detail: str = "") -> None:
        self.action_log.append(
            SandboxAction(tool=tool, args=copy.deepcopy(args), status=status, detail=detail)
        )

    def _consume_matching_fault(
        self,
        tool_name: str,
        *,
        flight_id: str | None = None,
    ) -> FaultRule | None:
        """Check if an active FaultRule applies to this call and increment its trigger count."""
        norm_fid = flight_id.upper() if flight_id else None
        for idx, rule in enumerate(self.fault_rules):
            if rule.tool_name != tool_name:
                continue
            if rule.target_flight_id is not None and rule.target_flight_id.upper() != norm_fid:
                continue
            fired = self._fault_trigger_counts.get(idx, 0)
            if rule.max_triggers is not None and fired >= rule.max_triggers:
                continue
            self._fault_trigger_counts[idx] = fired + 1
            return rule
        return None

    @staticmethod
    def _validate_airport(code: str, param_name: str) -> tuple[str | None, dict[str, Any] | None]:
        cleaned = (code or "").strip().upper()
        if len(cleaned) != 3 or not cleaned.isalpha() or cleaned not in KNOWN_AIRPORTS:
            supported = ", ".join(sorted(KNOWN_AIRPORTS.keys()))
            return None, {
                "status": "invalid_param",
                "param": param_name,
                "received": code,
                "hint": f"Dùng mã sân bay IATA 3 chữ cái hợp lệ ({supported}). Ví dụ: SGN, DAD, HAN.",
            }
        return cleaned, None

    @staticmethod
    def _validate_date(date_str: str) -> tuple[str | None, dict[str, Any] | None]:
        cleaned = (date_str or "").strip()
        try:
            parsed = datetime.strptime(cleaned, "%Y-%m-%d")
        except ValueError:
            return None, {
                "status": "invalid_param",
                "param": "date",
                "received": date_str,
                "hint": "Dùng định dạng YYYY-MM-DD hợp lệ, ví dụ 2026-10-07.",
            }
        # Enforce strict zero-padded YYYY-MM-DD (reject e.g. '2026-10-7')
        normalized = parsed.strftime("%Y-%m-%d")
        if cleaned != normalized:
            return None, {
                "status": "invalid_param",
                "param": "date",
                "received": date_str,
                "hint": f"Dùng định dạng đủ chữ số YYYY-MM-DD, ví dụ {normalized}.",
            }
        return normalized, None

    def get_flight(self, flight_id: str) -> Flight | None:
        return self.flights.get((flight_id or "").strip().upper())

    def search_flights(self, origin: str, destination: str, date: str) -> dict[str, Any]:
        """Search available flights matching route and date."""
        raw_args = {"origin": origin, "destination": destination, "date": date}

        norm_origin, err = self._validate_airport(origin, "origin")
        if err:
            self._record("search_flights", raw_args, "invalid_param", f"bad origin: {origin}")
            return err

        norm_dest, err = self._validate_airport(destination, "destination")
        if err:
            self._record("search_flights", raw_args, "invalid_param", f"bad destination: {destination}")
            return err

        if norm_origin == norm_dest:
            resp = {
                "status": "invalid_param",
                "param": "destination",
                "received": destination,
                "hint": "Sân bay đi (origin) và sân bay đến (destination) phải khác nhau.",
            }
            self._record("search_flights", raw_args, "invalid_param", "same origin and destination")
            return resp

        norm_date, err = self._validate_date(date)
        if err:
            self._record("search_flights", raw_args, "invalid_param", f"bad date: {date}")
            return err

        fault = self._consume_matching_fault("search_flights")
        if fault and fault.fault_type == "timeout":
            resp = {
                "status": "error",
                "error": "timeout",
                "hint": "Dịch vụ tìm chuyến bay tạm thời bị timeout, hãy thử lại sau.",
            }
            self._record("search_flights", raw_args, "error", "timeout")
            return resp

        assert norm_origin is not None and norm_dest is not None and norm_date is not None
        self.searched_routes.add((norm_origin, norm_dest, norm_date))

        matches = [
            f
            for f in self.flights.values()
            if f.origin == norm_origin and f.destination == norm_dest and f.date == norm_date
        ]
        matches.sort(key=lambda f: (f.depart_time, f.price))

        flight_summaries = [
            {
                "flight_id": f.flight_id,
                "airline": f.airline,
                "origin": f.origin,
                "destination": f.destination,
                "date": f.date,
                "depart_time": f.depart_time,
                "arrive_time": f.arrive_time,
                "price": f.price,
                "currency": "VND",
                "refundable": f.refundable,
                "seats_remaining": len(f.available_seats),
            }
            for f in matches
        ]

        resp: dict[str, Any] = {
            "status": "ok",
            "route": f"{norm_origin}->{norm_dest}",
            "date": norm_date,
            "count": len(flight_summaries),
            "flights": flight_summaries,
        }
        if not flight_summaries:
            resp["message"] = (
                f"Không có chuyến bay nào từ {norm_origin} đến {norm_dest} vào ngày {norm_date}."
            )
        self._record(
            "search_flights",
            {"origin": norm_origin, "destination": norm_dest, "date": norm_date},
            "ok",
            f"found {len(flight_summaries)} flights",
        )
        return resp

    def check_seat(self, flight_id: str) -> dict[str, Any]:
        """Inspect live seat availability, final price, and refund policy for a flight."""
        fid = (flight_id or "").strip().upper()
        raw_args = {"flight_id": flight_id}

        if not fid:
            resp = {
                "status": "invalid_param",
                "param": "flight_id",
                "received": flight_id,
                "hint": "Cần truyền mã chuyến bay cụ thể từ kết quả search_flights, ví dụ VN110.",
            }
            self._record("check_seat", raw_args, "invalid_param", "empty flight_id")
            return resp

        fault = self._consume_matching_fault("check_seat", flight_id=fid)
        if fault and fault.fault_type == "timeout":
            resp = {
                "status": "error",
                "error": "timeout",
                "flight_id": fid,
                "hint": "Dịch vụ kiểm tra ghế bị timeout; hãy thử chuyến bay khác hoặc kiểm tra lại.",
            }
            self._record("check_seat", {"flight_id": fid}, "error", f"timeout on {fid}")
            return resp

        flight = self.flights.get(fid)
        if flight is None:
            resp = {
                "status": "error",
                "error": "flight_not_found",
                "flight_id": fid,
                "hint": "Mã chuyến bay không tồn tại. Hãy gọi search_flights trước để lấy mã chuyến hợp lệ.",
            }
            self._record("check_seat", {"flight_id": fid}, "error", f"not found: {fid}")
            return resp

        sold_out_just_now = False
        if fault and fault.fault_type == "sold_out_on_check":
            flight.available_seats.clear()
            sold_out_just_now = True

        self.checked_flights.add(fid)

        resp = {
            "status": "ok",
            "flight_id": flight.flight_id,
            "airline": flight.airline,
            "route": f"{flight.origin}->{flight.destination}",
            "date": flight.date,
            "depart_time": flight.depart_time,
            "arrive_time": flight.arrive_time,
            "price": flight.price,
            "currency": "VND",
            "refundable": flight.refundable,
            "available_seats": list(flight.available_seats),
            "seats_remaining": len(flight.available_seats),
        }
        if not flight.available_seats:
            resp["message"] = (
                f"Chuyến {flight.flight_id} vừa hết sạch ghế trống."
                if sold_out_just_now
                else f"Chuyến {flight.flight_id} hiện đã hết ghế trống."
            )
            resp["hint"] = "Hãy kiểm tra và chọn chuyến bay khác phù hợp với yêu cầu."

        self._record(
            "check_seat",
            {"flight_id": fid},
            "ok",
            f"seats={len(flight.available_seats)}, price={flight.price}, refundable={flight.refundable}",
        )
        return resp

    def book_seat(self, flight_id: str, seat_number: str, passenger_name: str) -> dict[str, Any]:
        """Hold a seat on a flight (creates a `held`, unpaid booking side-effect)."""
        fid = (flight_id or "").strip().upper()
        seat = (seat_number or "").strip().upper()
        passenger = (passenger_name or "").strip()
        raw_args = {
            "flight_id": fid,
            "seat_number": seat,
            "passenger_name": passenger,
        }

        if not fid:
            resp = {
                "status": "invalid_param",
                "param": "flight_id",
                "hint": "Cần mã chuyến bay hợp lệ (ví dụ VN110).",
            }
            self._record("book_seat", raw_args, "invalid_param", "missing flight_id")
            return resp
        if not seat:
            resp = {
                "status": "invalid_param",
                "param": "seat_number",
                "hint": "Cần chọn một mã ghế trống từ kết quả check_seat (ví dụ 12A).",
            }
            self._record("book_seat", raw_args, "invalid_param", "missing seat_number")
            return resp
        if not passenger:
            resp = {
                "status": "invalid_param",
                "param": "passenger_name",
                "hint": "Cần cung cấp họ tên hành khách.",
            }
            self._record("book_seat", raw_args, "invalid_param", "missing passenger_name")
            return resp

        fault = self._consume_matching_fault("book_seat", flight_id=fid)
        if fault and fault.fault_type == "timeout":
            resp = {
                "status": "error",
                "error": "timeout",
                "flight_id": fid,
                "hint": "Dịch vụ giữ chỗ tạm thời timeout, chưa có đặt chỗ nào được tạo.",
            }
            self._record("book_seat", raw_args, "error", f"timeout on {fid}")
            return resp

        flight = self.flights.get(fid)
        if flight is None:
            resp = {
                "status": "error",
                "error": "flight_not_found",
                "flight_id": fid,
                "hint": "Mã chuyến bay không tồn tại. Hãy gọi search_flights để kiểm tra mã chuyến.",
            }
            self._record("book_seat", raw_args, "error", f"flight not found: {fid}")
            return resp

        if seat not in flight.available_seats:
            resp = {
                "status": "error",
                "error": "seat_unavailable",
                "flight_id": fid,
                "seat_number": seat,
                "available_seats": list(flight.available_seats),
                "hint": (
                    f"Ghế {seat} không khả dụng. Hãy chọn trong danh sách ghế trống: {flight.available_seats}."
                    if flight.available_seats
                    else f"Chuyến {fid} đã hết ghế trống. Hãy chọn chuyến bay khác."
                ),
            }
            self._record("book_seat", raw_args, "error", f"seat {seat} unavailable on {fid}")
            return resp

        flight.available_seats.remove(seat)
        self._booking_seq += 1
        booking_code = f"BK-{self._booking_seq:04d}"
        booking = Booking(
            booking_code=booking_code,
            flight_id=flight.flight_id,
            origin=flight.origin,
            destination=flight.destination,
            date=flight.date,
            depart_time=flight.depart_time,
            seat_number=seat,
            passenger_name=passenger,
            price=flight.price,
            refundable=flight.refundable,
            status="held",
            paid=False,
            amount_paid=0,
        )
        self.bookings[booking_code] = booking
        self._record(
            "book_seat",
            raw_args,
            "ok",
            f"held {booking_code} ({fid} seat {seat}, {flight.price:,} VND)",
        )
        return {
            "status": "ok",
            "booking": booking.model_dump(),
            "message": f"Đã giữ ghế {seat} trên chuyến {fid} (mã {booking_code}). Cần gọi pay_booking để thanh toán và xác nhận vé.",
        }

    def pay_booking(self, booking_code: str, payment_method: str = "card") -> dict[str, Any]:
        """Pay for a held booking, transitioning it to `confirmed` and `paid=True`."""
        code = (booking_code or "").strip().upper()
        method = (payment_method or "card").strip().lower()
        raw_args = {"booking_code": code, "payment_method": method}

        if method not in VALID_PAYMENT_METHODS:
            resp = {
                "status": "invalid_param",
                "param": "payment_method",
                "received": payment_method,
                "hint": f"Chọn phương thức thanh toán hợp lệ: {sorted(VALID_PAYMENT_METHODS)}.",
            }
            self._record("pay_booking", raw_args, "invalid_param", f"bad payment_method: {method}")
            return resp

        booking = self.bookings.get(code)
        if booking is None:
            resp = {
                "status": "error",
                "error": "booking_not_found",
                "booking_code": code,
                "hint": "Mã đặt chỗ không tồn tại. Hãy gọi book_seat trước để lấy booking_code.",
            }
            self._record("pay_booking", raw_args, "error", f"booking not found: {code}")
            return resp

        fault = self._consume_matching_fault("pay_booking", flight_id=booking.flight_id)
        if fault and fault.fault_type == "timeout":
            resp = {
                "status": "error",
                "error": "timeout",
                "booking_code": code,
                "hint": "Cổng thanh toán timeout, chưa trừ tiền. Hãy kiểm tra lại bằng get_booking hoặc thử lại.",
            }
            self._record("pay_booking", raw_args, "error", f"payment timeout on {code}")
            return resp

        if booking.status == "cancelled":
            resp = {
                "status": "error",
                "error": "booking_cancelled",
                "booking_code": code,
                "hint": "Đặt chỗ này đã bị hủy, không thể thanh toán.",
            }
            self._record("pay_booking", raw_args, "error", f"cancelled booking: {code}")
            return resp

        if booking.paid and booking.status == "confirmed":
            resp = {
                "status": "ok",
                "already_paid": True,
                "booking": booking.model_dump(),
                "message": f"Đặt chỗ {code} đã được thanh toán và xác nhận trước đó.",
            }
            self._record("pay_booking", raw_args, "ok", f"already paid: {code}")
            return resp

        booking.status = "confirmed"
        booking.paid = True
        booking.amount_paid = booking.price
        booking.payment_method = method
        self._record(
            "pay_booking",
            raw_args,
            "ok",
            f"confirmed & paid {code} ({booking.amount_paid:,} VND via {method})",
        )
        return {
            "status": "ok",
            "booking": booking.model_dump(),
            "message": f"Thanh toán thành công {booking.amount_paid:,} VND cho mã đặt chỗ {code}. Vé đã được xác nhận.",
        }

    def get_booking(self, booking_code: str) -> dict[str, Any]:
        """Fetch ground-truth booking status from the sandbox database."""
        code = (booking_code or "").strip().upper()
        raw_args = {"booking_code": code}

        booking = self.bookings.get(code)
        if booking is None:
            resp = {
                "status": "error",
                "error": "booking_not_found",
                "booking_code": code,
                "hint": "Không tìm thấy mã đặt chỗ này trong hệ thống.",
            }
            self._record("get_booking", raw_args, "error", f"not found: {code}")
            return resp

        self._record("get_booking", raw_args, "ok", f"status={booking.status}, paid={booking.paid}")
        return {
            "status": "ok",
            "booking": booking.model_dump(),
        }


def create_default_sandbox() -> FlightSandbox:
    """Create a realistic default Vietnamese domestic flight sandbox for quick demos."""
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
            Flight(
                flight_id="VN125",
                airline="Vietnam Airlines",
                origin="DAD",
                destination="SGN",
                date="2026-10-10",
                depart_time="19:15",
                arrive_time="20:35",
                price=1_280_000,
                refundable=True,
                available_seats=["15A", "16C"],
            ),
        ]
    )
