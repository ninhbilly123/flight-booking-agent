"""From-scratch ReAct Agent loop explicitly demonstrating the 5-step Model vs Harness boundary.

Implements Section 01.4 of the lecture WITHOUT `create_agent` or LangGraph executors:
  Step 1 [Harness]: Build context (SystemMessage + HumanMessage + conversation history).
  Step 2 [Model]  : Propose `tool_calls` via `model.bind_tools(tools).invoke(messages)`.
  Step 3 [Harness]: Validate tool name/args & run Checklist #1 (`PermissionGate` + `Constraints`),
                    then execute the Python tool function.
  Step 4 [Harness]: Append structured JSON `ToolMessage(tool_call_id=...)` to message history
                    and record per-step token accumulation (`O(N^2)` curve).
  Step 5 [Harness]: Evaluate Checklist #2 (`is_done`) -> #3 (`LOOP`) -> #4 (`STALL`) -> #5 (`BUDGET`).
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

from flight_agent.agents.prompts import (
    build_base_system_prompt,
    format_confirmed_bookings_summary,
)
from flight_agent.config import extract_reasoning_and_clean, extract_usage, invoke_with_retry
from flight_agent.harness.checklist import AgentRunResult, FlightHarness, TerminationReason
from flight_agent.tools import create_flight_tools


class ReActScratchAgent:
    """Transparent from-scratch ReAct loop governed by `FlightHarness`."""

    name: str = "react_scratch"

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
        self.tool_map: dict[str, BaseTool] = {t.name: t for t in self.tools}
        self.system_prompt = system_prompt or build_base_system_prompt(harness.constraints)
        self.max_retries = max_retries

    def _execute_tool_safely(self, tool_name: str, args: dict[str, Any]) -> str:
        """Layer-1 Hallucination guard: reject unknown tools & schema errors as structured JSON."""
        tool_obj = self.tool_map.get(tool_name)
        if tool_obj is None:
            return json.dumps(
                {
                    "status": "error",
                    "error": "unknown_tool",
                    "tool_name": tool_name,
                    "available_tools": sorted(self.tool_map.keys()),
                    "hint": f"Tool '{tool_name}' không tồn tại. Chỉ gọi một trong: {sorted(self.tool_map.keys())}.",
                },
                ensure_ascii=False,
            )

        try:
            raw_out = tool_obj.invoke(args)
            return raw_out if isinstance(raw_out, str) else json.dumps(raw_out, ensure_ascii=False)
        except Exception as exc:
            return json.dumps(
                {
                    "status": "invalid_param",
                    "error": "tool_validation_error",
                    "tool_name": tool_name,
                    "detail": str(exc),
                    "hint": f"Tham số truyền cho `{tool_name}` không đúng schema. Hãy kiểm tra lại tên và kiểu tham số.",
                },
                ensure_ascii=False,
            )

    def run(self, user_goal: str, *, scenario_id: str = "") -> AgentRunResult:
        """Execute the explicit 5-step Agent Loop from scratch until a Harness exit triggers."""
        # Step 1 [Harness]: Build initial context
        messages: list[BaseMessage] = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=user_goal),
        ]
        bound_model = self.model.bind_tools(self.tools)
        final_answer = ""

        # Hard outer safety ceiling (never infinite even if budget_limits.max_steps is huge)
        hard_loop_cap = max(self.harness.budget_tracker.limits.max_steps + 5, 25)

        for _ in range(hard_loop_cap):
            # Step 2 [Model]: Ask LLM to reason and propose next `tool_calls`
            ai_msg = invoke_with_retry(
                lambda: bound_model.invoke(messages),
                max_retries=self.max_retries,
            )
            if not isinstance(ai_msg, AIMessage):
                ai_msg = AIMessage(content=str(ai_msg))

            messages.append(ai_msg)

            reasoning, visible_text = extract_reasoning_and_clean(ai_msg)
            usage = extract_usage(ai_msg, prompt_messages=messages[:-1])
            tool_calls = list(getattr(ai_msg, "tool_calls", None) or [])

            turn_verdict = self.harness.on_model_response(
                usage=usage,
                reasoning=reasoning,
                visible_text=visible_text,
                has_tool_calls=bool(tool_calls),
            )

            # Model returned no tool calls -> Harness decides STOP or pushback on Hallucination
            if not tool_calls:
                final_answer = visible_text
                if turn_verdict.action == "FEEDBACK_AND_CONTINUE" and turn_verdict.feedback_message:
                    messages.append(HumanMessage(content=turn_verdict.feedback_message))
                    continue
                break

            # Step 3, 4 & 5 [Harness]: Execute each proposed tool call under full Checklist control
            stopped_reason: TerminationReason | None = None
            for idx, tc in enumerate(tool_calls):
                tool_name = str(tc.get("name", ""))
                raw_args = tc.get("args") or {}
                args = dict(raw_args) if isinstance(raw_args, dict) else {"value": raw_args}
                call_id = str(tc.get("id") or f"call_{self.harness.budget_tracker.llm_steps}_{idx}")

                # Checklist #1 (Before tool): PermissionGate + Constraints Guard
                pre = self.harness.before_tool(tool_name, args)
                if pre.action == "STOP_NEED_HUMAN":
                    stopped_reason = TerminationReason.NEED_HUMAN
                    if self.harness.handoff is not None:
                        final_answer = self.harness.handoff.to_markdown()
                    break

                if pre.action == "RETURN_ERROR":
                    obs_str = pre.error_payload or '{"status": "denied_by_harness"}'
                else:
                    # Step 3 [Harness]: Execute tool safely
                    obs_str = self._execute_tool_safely(tool_name, args)

                # Step 4 [Harness]: Write structured observation linked by `tool_call_id`
                messages.append(ToolMessage(content=obs_str, tool_call_id=call_id, name=tool_name))

                # Step 5 [Harness]: Checklist #2 (is_done) -> #3 (LOOP) -> #4 (STALL) -> #5 (BUDGET)
                stopped_reason = self.harness.after_tool(tool_name, args, obs_str)
                if stopped_reason is not None:
                    if stopped_reason == TerminationReason.GOAL_ACHIEVED:
                        final_answer = format_confirmed_bookings_summary(
                            list(self.harness.sandbox.bookings.values())
                        )
                    elif self.harness.handoff is not None:
                        final_answer = self.harness.handoff.to_markdown()
                    break

            if stopped_reason is not None:
                break

        return self.harness.finalize(
            agent_name=self.name,
            final_answer=final_answer,
            scenario_id=scenario_id,
        )
