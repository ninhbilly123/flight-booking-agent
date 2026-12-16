"""Harness Checklist Orchestrator combining all 5 layers in exact lecture priority order.

Mandatory Checklist Order around each loop iteration (Section 03.2):
1. [Before tool]        PermissionGate + Constraints guard -> `NEED_HUMAN` (normal) or `DENY`.
2. [After observation]  Computational Sensor `is_done()`   -> `GOAL_ACHIEVED` (normal).
3. [After observation]  LoopDetector (duplicate/error)     -> `LOOP_DETECTED` (abnormal).
4. [After observation]  LoopDetector (no progress stall)   -> `STALL_DETECTED` (abnormal).
5. [After observation]  BudgetTracker (4 hard caps)        -> `BUDGET_EXCEEDED` (abnormal, LAST!).
"""

from __future__ import annotations

import json
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

from flight_agent.config import TokenUsage
from flight_agent.harness.constraints import Constraints
from flight_agent.harness.handoff import HandoffPackage, build_handoff_package
from flight_agent.harness.loop_detector import (
    BudgetLimits,
    BudgetTracker,
    LoopDetector,
    StepTokenPoint,
)
from flight_agent.harness.permissions import PermissionDecision, PermissionGate
from flight_agent.harness.sensors import AnswerVerifier, is_done
from flight_agent.sandbox import Booking, FlightSandbox


class TerminationReason(str, Enum):
    """Five formal termination types from Section 03.1."""

    GOAL_ACHIEVED = "GOAL_ACHIEVED"  # Kết A — Normal
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"  # Kết B — Abnormal (checked LAST)
    LOOP_DETECTED = "LOOP_DETECTED"  # Kết C — Abnormal
    STALL_DETECTED = "STALL_DETECTED"  # Kết D — Abnormal
    NEED_HUMAN = "NEED_HUMAN"  # Kết E — Normal (HITL)

    @property
    def is_normal(self) -> bool:
        return self in {TerminationReason.GOAL_ACHIEVED, TerminationReason.NEED_HUMAN}


class TraceEvent(BaseModel):
    """Structured step-by-step trace record for debugging and report analysis."""

    step: int
    event_type: Literal[
        "model_call",
        "permission_check",
        "tool_call",
        "harness_decision",
        "answer_verification",
    ]
    tool: str | None = None
    args: dict[str, Any] | None = None
    observation: str | None = None
    reasoning: str | None = None
    usage: TokenUsage | None = None
    cumulative_tokens: int = 0
    progress: str | None = None
    decision: str | None = None
    elapsed_seconds: float = 0.0


class PreToolVerdict(BaseModel):
    """Harness instruction returned right before executing a tool."""

    action: Literal["EXECUTE", "RETURN_ERROR", "STOP_NEED_HUMAN"]
    error_payload: str | None = None
    decision: PermissionDecision | None = None


class ModelTurnVerdict(BaseModel):
    """Harness instruction returned after a model response (especially when no tool was called)."""

    action: Literal["CONTINUE", "STOP", "FEEDBACK_AND_CONTINUE"]
    termination_reason: TerminationReason | None = None
    feedback_message: str | None = None


class AgentRunResult(BaseModel):
    """Unified output object produced by Scratch, ReAct, Plan-then-Execute, and Hybrid agents."""

    agent_name: str
    scenario_id: str = ""
    termination_reason: TerminationReason
    is_normal_exit: bool
    final_answer: str
    verified_done: bool
    hallucination_detected: bool = False
    hallucination_issues: list[str] = Field(default_factory=list)
    bookings: list[Booking] = Field(default_factory=list)
    handoff: HandoffPackage | None = None
    llm_calls: int = 0
    tool_calls: int = 0
    total_usage: TokenUsage = Field(default_factory=TokenUsage)
    estimated_cost_usd: float = 0.0
    elapsed_seconds: float = 0.0
    token_curve: list[StepTokenPoint] = Field(default_factory=list)
    trace: list[TraceEvent] = Field(default_factory=list)


class FlightHarness:
    """Shared 5-layer Harness orchestrator usable by both Scratch loops and LangChain Middleware."""

    def __init__(
        self,
        sandbox: FlightSandbox,
        constraints: Constraints,
        *,
        permission_gate: PermissionGate | None = None,
        loop_detector: LoopDetector | None = None,
        budget_tracker: BudgetTracker | None = None,
        budget_limits: BudgetLimits | None = None,
    ) -> None:
        self.sandbox = sandbox
        self.constraints = constraints
        self.permission_gate = permission_gate or PermissionGate()
        self.loop_detector = loop_detector or LoopDetector()
        self.budget_tracker = budget_tracker or BudgetTracker(limits=budget_limits)

        self.termination_reason: TerminationReason | None = None
        self.handoff: HandoffPackage | None = None
        self.trace: list[TraceEvent] = []
        self._extra_notes: list[str] = []
        self._last_permission_decision: PermissionDecision | None = None
        self._hallucination_detected: bool = False
        self._hallucination_issues: list[str] = []
        self._no_tool_reject_count: int = 0

    def reset(self) -> None:
        self.permission_gate.reset()
        self.loop_detector.reset()
        self.budget_tracker.reset()
        self.termination_reason = None
        self.handoff = None
        self.trace = []
        self._extra_notes = []
        self._last_permission_decision = None
        self._hallucination_detected = False
        self._hallucination_issues = []
        self._no_tool_reject_count = 0

    def _log(
        self,
        event_type: Literal[
            "model_call",
            "permission_check",
            "tool_call",
            "harness_decision",
            "answer_verification",
        ],
        *,
        tool: str | None = None,
        args: dict[str, Any] | None = None,
        observation: str | None = None,
        reasoning: str | None = None,
        usage: TokenUsage | None = None,
        decision: str | None = None,
    ) -> None:
        progress = self.constraints.compute_progress(self.sandbox)
        self.trace.append(
            TraceEvent(
                step=self.budget_tracker.llm_steps,
                event_type=event_type,
                tool=tool,
                args=args,
                observation=observation,
                reasoning=reasoning,
                usage=usage,
                cumulative_tokens=self.budget_tracker.total_usage.total_tokens,
                progress=progress.constraints_ratio,
                decision=decision,
                elapsed_seconds=self.budget_tracker.elapsed_seconds,
            )
        )

    def _trigger_stop(
        self,
        reason: TerminationReason,
        note: str = "",
        *,
        permission_decision: PermissionDecision | None = None,
    ) -> TerminationReason:
        self.termination_reason = reason
        if note:
            self._extra_notes.append(note)
        if reason != TerminationReason.GOAL_ACHIEVED:
            self.handoff = build_handoff_package(
                termination_reason=reason.value,
                sandbox=self.sandbox,
                constraints=self.constraints,
                permission_decision=permission_decision or self._last_permission_decision,
                extra_notes=self._extra_notes,
            )
        self._log("harness_decision", decision=f"{reason.value}: {note}".strip(": "))
        return reason

    def before_tool(self, tool_name: str, args: dict[str, Any]) -> PreToolVerdict:
        """Checklist #1: Check permission & constraints BEFORE executing any tool."""
        decision = self.permission_gate.check(tool_name, args, self.sandbox, self.constraints)
        self._last_permission_decision = decision
        self._log(
            "permission_check",
            tool=tool_name,
            args=args,
            decision=f"{decision.status}: {'; '.join(decision.reasons)}".strip(": "),
        )

        if decision.status == "NEED_HUMAN":
            self._trigger_stop(
                TerminationReason.NEED_HUMAN,
                "; ".join(decision.reasons),
                permission_decision=decision,
            )
            return PreToolVerdict(action="STOP_NEED_HUMAN", decision=decision)

        if decision.status == "DENY":
            payload = json.dumps(
                {
                    "status": "denied_by_harness",
                    "error": "constraint_or_policy_violation",
                    "reasons": decision.reasons,
                    "hint": "Hành động bị Harness chặn vì vi phạm ràng buộc hoặc bị từ chối. Hãy chọn phương án khác thỏa mãn toàn bộ yêu cầu gốc.",
                },
                ensure_ascii=False,
            )
            self._extra_notes.append(
                f"Harness chặn `{tool_name}({args})`: {'; '.join(decision.reasons)}"
            )
            return PreToolVerdict(action="RETURN_ERROR", error_payload=payload, decision=decision)

        return PreToolVerdict(action="EXECUTE", decision=decision)

    def after_tool(
        self,
        tool_name: str,
        args: dict[str, Any],
        observation: dict[str, Any] | str,
    ) -> TerminationReason | None:
        """Run Checklist #2 -> #3 -> #4 -> #5 in STRICT priority order after a tool finishes."""
        self.budget_tracker.record_tool_step()
        obs_str = (
            observation
            if isinstance(observation, str)
            else json.dumps(observation, ensure_ascii=False)
        )
        self._log("tool_call", tool=tool_name, args=args, observation=obs_str)

        # Checklist #2: Computational Sensor is_done()
        done_res = is_done(self.sandbox, self.constraints)
        if done_res.done:
            return self._trigger_stop(TerminationReason.GOAL_ACHIEVED, done_res.reason)

        # Checklist #3 & #4: LoopDetector (LOOP first, then STALL)
        progress = self.constraints.compute_progress(self.sandbox)
        loop_res = self.loop_detector.check(tool_name, args, observation, progress.key)
        if loop_res.signal == "LOOP":
            return self._trigger_stop(TerminationReason.LOOP_DETECTED, loop_res.detail)
        if loop_res.signal == "STALL":
            return self._trigger_stop(TerminationReason.STALL_DETECTED, loop_res.detail)

        # Checklist #5 (MUST BE LAST): 4-cap BudgetTracker
        budget_msg = self.budget_tracker.check_exceeded()
        if budget_msg is not None:
            return self._trigger_stop(TerminationReason.BUDGET_EXCEEDED, budget_msg)

        return None

    def on_model_response(
        self,
        *,
        usage: TokenUsage,
        reasoning: str | None,
        visible_text: str,
        has_tool_calls: bool,
    ) -> ModelTurnVerdict:
        """Record model step usage and verify completion if the model decides to stop calling tools."""
        self.budget_tracker.record_llm_step(usage)
        self._log(
            "model_call",
            reasoning=reasoning,
            observation=visible_text[:400] if visible_text else None,
            usage=usage,
            decision="tool_calls" if has_tool_calls else "final_text",
        )

        if has_tool_calls:
            return ModelTurnVerdict(action="CONTINUE")

        # Model chose not to call any tool -> verify with Computational Sensor + AnswerVerifier
        done_res = is_done(self.sandbox, self.constraints)
        verify_res = AnswerVerifier.verify(visible_text, self.sandbox, self.constraints)
        if verify_res.hallucination_detected:
            self._hallucination_detected = True
            self._hallucination_issues.extend(verify_res.issues)
            self._log(
                "answer_verification",
                decision="HALLUCINATION_DETECTED: " + "; ".join(verify_res.issues),
            )

        if done_res.done:
            self._trigger_stop(TerminationReason.GOAL_ACHIEVED, done_res.reason)
            return ModelTurnVerdict(
                action="STOP",
                termination_reason=TerminationReason.GOAL_ACHIEVED,
            )

        # Model stopped without finishing: either it hallucinated success OR it gave up legitimately
        self._no_tool_reject_count += 1

        # If model hallucinated completion and we still have budget, push back once to force real tool use
        if verify_res.hallucination_detected and self._no_tool_reject_count <= 1:
            budget_msg = self.budget_tracker.check_exceeded()
            if budget_msg is None:
                feedback = (
                    "CẢNH BÁO TỪ HARNESS: Kiểm chứng bằng code xác nhận bạn CHƯA hoàn thành đặt & thanh toán vé thật "
                    f"({done_res.reason}). Các lỗi phát hiện: {'; '.join(verify_res.issues)}. "
                    "Tuyệt đối không bịa mã đặt chỗ; hãy gọi tool thực tế hoặc báo rõ lý do không thể đặt."
                )
                self._extra_notes.append("Harness đã chặn câu trả lời hallucination của Agent.")
                return ModelTurnVerdict(
                    action="FEEDBACK_AND_CONTINUE",
                    feedback_message=feedback,
                )

        # Otherwise model stopped without achieving goal -> classify as STALL (unless budget hit? No: STALL precedes BUDGET!)
        note = (
            "Model dừng gọi tool khi chưa đạt tiêu chí is_done(). "
            + (f"Phát hiện hallucination: {'; '.join(verify_res.issues)}. " if verify_res.hallucination_detected else "")
            + done_res.reason
        )
        self._trigger_stop(TerminationReason.STALL_DETECTED, note)
        return ModelTurnVerdict(
            action="STOP",
            termination_reason=TerminationReason.STALL_DETECTED,
        )

    def finalize(
        self,
        *,
        agent_name: str,
        final_answer: str,
        scenario_id: str = "",
    ) -> AgentRunResult:
        """Produce the unified `AgentRunResult`, guaranteeing non-silent handoff on abnormal exits."""
        done_res = is_done(self.sandbox, self.constraints)
        verify_res = AnswerVerifier.verify(final_answer, self.sandbox, self.constraints)
        if verify_res.hallucination_detected:
            self._hallucination_detected = True
            for issue in verify_res.issues:
                if issue not in self._hallucination_issues:
                    self._hallucination_issues.append(issue)

        reason = self.termination_reason
        if reason is None:
            if done_res.done:
                reason = self._trigger_stop(TerminationReason.GOAL_ACHIEVED, done_res.reason)
            else:
                budget_msg = self.budget_tracker.check_exceeded()
                if budget_msg is not None:
                    reason = self._trigger_stop(TerminationReason.BUDGET_EXCEEDED, budget_msg)
                else:
                    reason = self._trigger_stop(TerminationReason.STALL_DETECTED, done_res.reason)

        if reason != TerminationReason.GOAL_ACHIEVED and self.handoff is None:
            self.handoff = build_handoff_package(
                termination_reason=reason.value,
                sandbox=self.sandbox,
                constraints=self.constraints,
                permission_decision=self._last_permission_decision,
                extra_notes=self._extra_notes,
            )

        return AgentRunResult(
            agent_name=agent_name,
            scenario_id=scenario_id,
            termination_reason=reason,
            is_normal_exit=reason.is_normal,
            final_answer=final_answer,
            verified_done=done_res.done,
            hallucination_detected=self._hallucination_detected,
            hallucination_issues=list(self._hallucination_issues),
            bookings=list(self.sandbox.bookings.values()),
            handoff=self.handoff,
            llm_calls=self.budget_tracker.llm_steps,
            tool_calls=self.budget_tracker.tool_steps,
            total_usage=self.budget_tracker.total_usage,
            estimated_cost_usd=self.budget_tracker.estimated_cost_usd,
            elapsed_seconds=self.budget_tracker.elapsed_seconds,
            token_curve=list(self.budget_tracker.token_curve),
            trace=list(self.trace),
        )
