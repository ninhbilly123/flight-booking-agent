"""Custom LangChain 1.x `AgentMiddleware` bridging `create_agent` with `FlightHarness`.

Intercepts the LangChain 1.6 agent graph using:
- `before_model`   (`can_jump_to=["end"]`): Short-circuits cleanly once Harness sets a termination reason.
- `wrap_model_call`: Applies exponential-backoff retries on transient 502/504/429 proxy errors.
- `after_model`    (`can_jump_to=["end", "model"]`): Logs LLM usage/reasoning and verifies completion / blocks Hallucination.
- `wrap_tool_call` : Runs Checklist #1 (`PermissionGate` + `Constraints`) BEFORE tool execution
                     and Checklist #2 -> #5 (`is_done`, `LOOP`, `STALL`, `BUDGET`) AFTER tool execution.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain.agents.middleware.types import ModelRequest, ModelResponse, ToolCallRequest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import Command

from flight_agent.config import extract_reasoning_and_clean, extract_usage, invoke_with_retry
from flight_agent.harness.checklist import FlightHarness

# Internal planning tools injected by LangChain built-in middlewares (e.g. TodoListMiddleware)
_INTERNAL_PLANNING_TOOLS = {"write_todos"}


def _extract_tool_content(result: ToolMessage | Command[Any]) -> str:
    if isinstance(result, ToolMessage):
        return result.content if isinstance(result.content, str) else str(result.content)
    if isinstance(result, Command):
        update = getattr(result, "update", None)
        if isinstance(update, dict):
            msgs = update.get("messages") or []
            for m in reversed(msgs):
                if isinstance(m, ToolMessage):
                    return m.content if isinstance(m.content, str) else str(m.content)
        return json.dumps({"status": "ok", "command": "updated_state"}, ensure_ascii=False)
    return str(result)


class FlightHarnessMiddleware(AgentMiddleware):
    """Enforces all 5 FlightHarness layers inside LangChain 1.x `create_agent`."""

    def __init__(
        self,
        harness: FlightHarness,
        *,
        max_retries: int = 4,
        annotate_replan_hint: bool = False,
    ) -> None:
        super().__init__()
        self.harness = harness
        self.max_retries = max_retries
        self.annotate_replan_hint = annotate_replan_hint
        self.plan_updates: int = 0

    @hook_config(can_jump_to=["end"])
    def before_model(self, state: dict[str, Any], runtime: Runtime[Any]) -> dict[str, Any] | None:
        """Stop immediately before invoking the LLM again if Harness already terminated."""
        if self.harness.termination_reason is not None:
            return {"jump_to": "end"}
        return None

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        """Protect every model call inside `create_agent` with transient-error backoff."""
        return invoke_with_retry(
            lambda: handler(request),
            max_retries=self.max_retries,
        )

    @hook_config(can_jump_to=["end", "model"])
    def after_model(self, state: dict[str, Any], runtime: Runtime[Any]) -> dict[str, Any] | None:
        """Record model usage/reasoning and run `is_done` + `AnswerVerifier` when model stops calling tools."""
        messages: list[BaseMessage] = list(state.get("messages") or [])
        if not messages:
            return None

        last_msg = messages[-1]
        if not isinstance(last_msg, AIMessage):
            return None

        reasoning, visible_text = extract_reasoning_and_clean(last_msg)
        usage = extract_usage(last_msg, prompt_messages=messages[:-1])
        tool_calls = list(getattr(last_msg, "tool_calls", None) or [])

        verdict = self.harness.on_model_response(
            usage=usage,
            reasoning=reasoning,
            visible_text=visible_text,
            has_tool_calls=bool(tool_calls),
        )

        if verdict.action == "FEEDBACK_AND_CONTINUE" and verdict.feedback_message:
            return {
                "messages": [HumanMessage(content=verdict.feedback_message)],
                "jump_to": "model",
            }
        if verdict.action == "STOP":
            return {"jump_to": "end"}
        return None

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        """Wrap tool execution with Checklist #1 (before) and Checklist #2..#5 (after)."""
        tc = request.tool_call
        tool_name = str(tc.get("name", ""))
        raw_args = tc.get("args") or {}
        args = dict(raw_args) if isinstance(raw_args, dict) else {"value": raw_args}
        call_id = str(tc.get("id") or "tool_call")

        # Short-circuit remaining calls in a parallel batch if Harness already stopped
        if self.harness.termination_reason is not None:
            return ToolMessage(
                content=json.dumps(
                    {
                        "status": "skipped",
                        "reason": f"Harness đã dừng vòng lặp ({self.harness.termination_reason.value}).",
                    },
                    ensure_ascii=False,
                ),
                tool_call_id=call_id,
                name=tool_name,
            )

        # Internal LangChain planning tool (`write_todos` from TodoListMiddleware)
        if tool_name in _INTERNAL_PLANNING_TOOLS:
            self.plan_updates += 1
            result = handler(request)
            todos = args.get("todos", [])
            self.harness._log(
                "harness_decision",
                tool=tool_name,
                args={"todos_count": len(todos) if isinstance(todos, list) else 0},
                decision=f"PLAN_UPDATE #{self.plan_updates}",
            )
            return result

        # Checklist #1 (BEFORE tool): PermissionGate + Constraints Guard
        pre = self.harness.before_tool(tool_name, args)
        if pre.action == "STOP_NEED_HUMAN":
            return ToolMessage(
                content=json.dumps(
                    {
                        "status": "need_human",
                        "reasons": pre.decision.reasons if pre.decision else [],
                        "message": "Harness tạm dừng hành động để chờ con người phê duyệt.",
                    },
                    ensure_ascii=False,
                ),
                tool_call_id=call_id,
                name=tool_name,
            )

        if pre.action == "RETURN_ERROR":
            obs_str = pre.error_payload or '{"status": "denied_by_harness"}'
            self.harness.after_tool(tool_name, args, obs_str)
            return ToolMessage(content=obs_str, tool_call_id=call_id, name=tool_name)

        # Execute tool via LangChain handler (catching validation/unknown-tool errors cleanly)
        if request.tool is None:
            obs_str = json.dumps(
                {
                    "status": "error",
                    "error": "unknown_tool",
                    "tool_name": tool_name,
                    "hint": f"Tool '{tool_name}' không tồn tại.",
                },
                ensure_ascii=False,
            )
            self.harness.after_tool(tool_name, args, obs_str)
            return ToolMessage(content=obs_str, tool_call_id=call_id, name=tool_name)

        try:
            tool_result = handler(request)
            obs_str = _extract_tool_content(tool_result)
        except Exception as exc:
            obs_str = json.dumps(
                {
                    "status": "invalid_param",
                    "error": "tool_validation_error",
                    "tool_name": tool_name,
                    "detail": str(exc),
                    "hint": f"Tham số truyền cho `{tool_name}` không hợp lệ.",
                },
                ensure_ascii=False,
            )
            tool_result = ToolMessage(content=obs_str, tool_call_id=call_id, name=tool_name)

        # Optionally annotate unexpected observations for Hybrid Re-plan pattern
        if self.annotate_replan_hint and isinstance(tool_result, ToolMessage):
            obs_str = self._maybe_append_replan_hint(obs_str)
            tool_result = ToolMessage(content=obs_str, tool_call_id=call_id, name=tool_name)

        # Checklist #2 (is_done) -> #3 (LOOP) -> #4 (STALL) -> #5 (BUDGET)
        self.harness.after_tool(tool_name, args, obs_str)
        return tool_result

    @staticmethod
    def _maybe_append_replan_hint(obs_str: str) -> str:
        """Flag significant environmental changes so Hybrid agent updates its plan (`write_todos`)."""
        try:
            data = json.loads(obs_str)
        except (TypeError, ValueError):
            return obs_str
        if not isinstance(data, dict):
            return obs_str

        changed = (
            data.get("status") in {"error", "invalid_param", "denied_by_harness"}
            or data.get("seats_remaining") == 0
        )
        if changed and "replan_note" not in data:
            data["replan_note"] = (
                "Observation thay đổi so với dự kiến — hãy cập nhật lại kế hoạch (write_todos) "
                "để chọn phương án dự phòng phù hợp."
            )
            return json.dumps(data, ensure_ascii=False)
        return obs_str
