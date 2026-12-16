"""Shared prompts and formatting utilities for all Flight Booking Agent implementations."""

from __future__ import annotations

from flight_agent.harness.checklist import AgentRunResult
from flight_agent.harness.constraints import Constraints
from flight_agent.sandbox import Booking


def build_base_system_prompt(constraints: Constraints) -> str:
    """Build a fair, tool-grounded base system prompt (Lesson from Demo 1 in lecture)."""
    return (
        "Bạn là trợ lý AI đặt vé máy bay chuyên nghiệp.\n"
        "QUY TẮC BẮT BUỘC:\n"
        "1. CHỈ sử dụng dữ liệu trả về từ các tool (search_flights, check_seat, book_seat, "
        "pay_booking, get_booking). Tuyệt đối KHÔNG tự bịa mã chuyến bay, mã ghế, giá vé hay mã đặt chỗ.\n"
        "2. Luôn tuân thủ 100% ràng buộc gốc của khách hàng:\n"
        f"{constraints.to_prompt_summary()}\n"
        "3. Quy trình chuẩn: tìm chuyến (search_flights) -> kiểm tra ghế & điều kiện hoàn hủy (check_seat) "
        "-> giữ ghế (book_seat) -> thanh toán xác nhận ngay bằng pay_booking (mặc định payment_method='card' "
        "nếu khách không chỉ định phương thức khác; Harness sẽ tự kiểm quyền nếu vượt hạn mức).\n"
        "4. Nếu tool trả về status='invalid_param' hoặc 'error' kèm trường 'hint', hãy đọc kỹ 'hint' "
        "để sửa tham số hoặc chuyển sang chuyến bay phù hợp khác.\n"
        "5. Nếu không có chuyến bay nào thỏa mãn ràng buộc, hãy thông báo trung thực thay vì đặt sai hoặc bịa kết quả."
    )


def format_confirmed_bookings_summary(bookings: list[Booking]) -> str:
    """Render a deterministic, hallucination-free confirmation summary from ground-truth bookings."""
    confirmed = [b for b in bookings if b.status == "confirmed" and b.paid]
    if not confirmed:
        return "Chưa có vé nào được xác nhận và thanh toán."

    lines = ["Đã hoàn tất đặt và thanh toán vé máy bay thành công:"]
    total = 0
    for b in confirmed:
        total += b.amount_paid
        refund_txt = "có hoàn hủy" if b.refundable else "không hoàn hủy"
        lines.append(
            f"- Mã đặt chỗ {b.booking_code}: chuyến {b.flight_id} "
            f"({b.origin}->{b.destination}, ngày {b.date} lúc {b.depart_time}), "
            f"ghế {b.seat_number}, hành khách {b.passenger_name}, "
            f"giá {b.amount_paid:,} VND ({refund_txt}), trạng thái: {b.status}."
        )
    if len(confirmed) > 1:
        lines.append(f"Tổng số tiền đã thanh toán: {total:,} VND.")
    return "\n".join(lines)


def format_token_curve_table(result: AgentRunResult) -> str:
    """Format per-turn token usage & cumulative O(N^2) growth as a readable ASCII/Markdown table."""
    lines = [
        f"=== TOKEN CURVE ({result.agent_name} | {result.termination_reason.value}) ===",
        f"{'Vòng':>4} | {'Input Tok':>10} | {'Output Tok':>10} | {'Turn Total':>10} | {'Tích lũy (Cum)':>14}",
        "-" * 60,
    ]
    for pt in result.token_curve:
        lines.append(
            f"{pt.step:>4} | {pt.input_tokens:>10,} | {pt.output_tokens:>10,} | "
            f"{pt.total_tokens:>10,} | {pt.cumulative_tokens:>14,}"
        )
    lines.append("-" * 60)
    lines.append(
        f"TỔNG | {result.total_usage.input_tokens:>10,} | "
        f"{result.total_usage.output_tokens:>10,} | "
        f"{result.total_usage.total_tokens:>10,} | "
        f"Cost≈${result.estimated_cost_usd:.5f}"
    )
    return "\n".join(lines)
