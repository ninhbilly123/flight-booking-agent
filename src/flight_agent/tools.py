"""LangChain 1.x `@tool` wrappers around `FlightSandbox`.

Every tool returns a clean, compact JSON string (`status: ok | invalid_param | error`)
so LLM observations stay structured and free of noisy raw text.
"""

from __future__ import annotations

import json
from typing import Literal

from langchain_core.tools import BaseTool, tool

from flight_agent.sandbox import FlightSandbox

ToolRiskLevel = Literal["READ", "WRITE", "HIGH_RISK"]

TOOL_RISK_LEVELS: dict[str, ToolRiskLevel] = {
    "search_flights": "READ",
    "check_seat": "READ",
    "get_booking": "READ",
    "book_seat": "WRITE",
    "pay_booking": "HIGH_RISK",
}


def _to_json(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False)


def create_flight_tools(sandbox: FlightSandbox) -> list[BaseTool]:
    """Bind the 5 flight booking mockup tools to a specific `FlightSandbox` instance."""

    @tool
    def search_flights(origin: str, destination: str, date: str) -> str:
        """Tìm chuyến bay theo mã sân bay IATA 3 chữ cái (VD: SGN, DAD, HAN) và ngày YYYY-MM-DD."""
        return _to_json(sandbox.search_flights(origin=origin, destination=destination, date=date))

    @tool
    def check_seat(flight_id: str) -> str:
        """Kiểm tra danh sách ghế trống thực tế, giá vé cuối và điều kiện hoàn hủy của một chuyến bay."""
        return _to_json(sandbox.check_seat(flight_id=flight_id))

    @tool
    def book_seat(flight_id: str, seat_number: str, passenger_name: str) -> str:
        """Giữ một ghế trống trên chuyến bay cho hành khách (tạo mã đặt chỗ trạng thái held, chưa thanh toán)."""
        return _to_json(
            sandbox.book_seat(
                flight_id=flight_id,
                seat_number=seat_number,
                passenger_name=passenger_name,
            )
        )

    @tool
    def pay_booking(booking_code: str, payment_method: str = "card") -> str:
        """Thanh toán cho mã đặt chỗ đang giữ (card | bank_transfer | e_wallet) để xác nhận vé."""
        return _to_json(
            sandbox.pay_booking(booking_code=booking_code, payment_method=payment_method)
        )

    @tool
    def get_booking(booking_code: str) -> str:
        """Tra cứu lại trạng thái thực tế của mã đặt chỗ trong hệ thống để đối chiếu xác nhận."""
        return _to_json(sandbox.get_booking(booking_code=booking_code))

    return [search_flights, check_seat, book_seat, pay_booking, get_booking]
