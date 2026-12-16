"""Pattern 3: Hybrid Agent (ReAct + Plan) using LangChain 1.x `TodoListMiddleware`.

Implements Section 02.3 of the lecture:
  Plan (via `write_todos`) -> Execute steps with tools -> Observe ->
  If observation deviates significantly (sold-out seat, timeout, constraint violation),
  RE-PLAN by updating `write_todos` and adapt seamlessly under `FlightHarnessMiddleware`.
"""

from __future__ import annotations

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, TodoListMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import BaseTool

from flight_agent.agents.middleware import FlightHarnessMiddleware
from flight_agent.agents.prompts import (
    build_base_system_prompt,
    format_confirmed_bookings_summary,
)
from flight_agent.config import extract_reasoning_and_clean
from flight_agent.harness.checklist import AgentRunResult, FlightHarness, TerminationReason
from flight_agent.tools import create_flight_tools


def _build_hybrid_system_prompt(base_prompt: str) -> str:
    return (
        f"{base_prompt}\n\n"
        "CHIẾN LƯỢC MẪU LAI (REACT + PLAN VỚI `write_todos`):\n"
        "1. BẮT ĐẦU bằng việc gọi `write_todos` để lập kế hoạch ngắn gọn gồm các bước chính "
        "(đặc biệt quan trọng để giữ tổng ngân sách nếu là vé khứ hồi hoặc có nhiều ràng buộc).\n"
        "2. Thực thi từng bước bằng các tool đặt vé (search_flights, check_seat, book_seat, pay_booking).\n"
        "3. KIỂM TRA BIẾN ĐỘNG (RE-PLAN): Ngay khi observation khác dự kiến (VD: chuyến rẻ nhất "
        "hết ghế `seats_remaining=0`, tool trả lỗi `timeout`/`invalid_param`, hoặc Harness chặn), "
        "hãy cập nhật lại kế hoạch qua `write_todos` để rẽ nhánh sang chuyến dự phòng thỏa ràng buộc, "
        "rồi tiếp tục thực thi cho tới khi hoàn tất."
    )


_CONCISE_TODO_SYSTEM_PROMPT = (
    "## Công cụ lập kế hoạch `write_todos`\n"
    "- Gọi `write_todos` 1 lần lúc bắt đầu để phác thảo 3-5 bước đặt vé ngắn gọn.\n"
    "- Chỉ gọi lại `write_todos` khi observation thay đổi bất ngờ (hết ghế, lỗi timeout, bị chặn ràng buộc) "
    "để lập lại kế hoạch (Re-plan). Không gọi `write_todos` lặp lại sau mỗi bước bình thường."
)

_CONCISE_TODO_TOOL_DESC = (
    "Tạo hoặc cập nhật danh sách kế hoạch các bước (todos: list[{content, status}]) "
    "khi khởi tạo kế hoạch hoặc cần lập lại kế hoạch (re-plan) do biến động môi trường."
)


class HybridPlanReActAgent:
    """Hybrid ReAct + Plan agent using LangChain 1.x `TodoListMiddleware` + `FlightHarnessMiddleware`."""

    name: str = "hybrid_plan_react"

    def __init__(
        self,
        model: BaseChatModel,
        harness: FlightHarness,
        *,
        tools: list[BaseTool] | None = None,
        system_prompt: str | None = None,
        max_retries: int = 4,
    ) -> None:
        self.model = model
        self.harness = harness
        self.tools: list[BaseTool] = tools or create_flight_tools(harness.sandbox)
        base_prompt = system_prompt or build_base_system_prompt(harness.constraints)
        self.system_prompt = _build_hybrid_system_prompt(base_prompt)
        self.max_retries = max_retries
        self.last_todos: list[dict] = []
        self.plan_update_count: int = 0

    def run(self, user_goal: str, *, scenario_id: str = "") -> AgentRunResult:
        """Run Hybrid Plan + ReAct loop through LangChain 1.x `create_agent`."""
        harness_mw = FlightHarnessMiddleware(
            self.harness,
            max_retries=self.max_retries,
            annotate_replan_hint=True,
        )
        # Allow slightly higher step headroom for `write_todos` planning/re-planning calls
        run_limit = max(self.harness.budget_tracker.limits.max_steps + 4, 16)

        graph = create_agent(
            model=self.model,
            tools=self.tools,
            system_prompt=self.system_prompt,
            middleware=[
                TodoListMiddleware(
                    system_prompt=_CONCISE_TODO_SYSTEM_PROMPT,
                    tool_description=_CONCISE_TODO_TOOL_DESC,
                ),
                harness_mw,
                ModelCallLimitMiddleware(run_limit=run_limit, exit_behavior="end"),
            ],
        )

        out = graph.invoke(
            {"messages": [HumanMessage(content=user_goal)]},
            config={"recursion_limit": max(run_limit * 4, 48)},
        )

        self.last_todos = list(out.get("todos") or [])
        self.plan_update_count = harness_mw.plan_updates
        final_answer = self._extract_final_answer(out.get("messages") or [])
        return self.harness.finalize(
            agent_name=self.name,
            final_answer=final_answer,
            scenario_id=scenario_id,
        )

    def _extract_final_answer(self, messages: list) -> str:
        if self.harness.termination_reason == TerminationReason.GOAL_ACHIEVED:
            return format_confirmed_bookings_summary(list(self.harness.sandbox.bookings.values()))
        if self.harness.handoff is not None:
            return self.harness.handoff.to_markdown()
        for msg in reversed(messages):
            if isinstance(msg, AIMessage):
                _, cleaned = extract_reasoning_and_clean(msg)
                if cleaned:
                    return cleaned
        return ""
