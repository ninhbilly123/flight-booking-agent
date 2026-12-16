"""Harness Layer 4: Loop Detection, Stall Detection, and 4-cap Budget Tracking.

Extends the lecture's `LoopDetector` (Section 03.4) to detect:
1. Duplicate `(tool, canonical_args)` calls in a sliding window.
2. Repeated identical error observations (e.g., 3 consecutive `timeout` errors).
3. Stalls where objective `progress` stays unchanged for `stall_n` steps.

And tracks the 4 hard loop budget caps (Section 01.6): steps, tokens, seconds, and cost.
"""

from __future__ import annotations

import json
import time
from collections import deque
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field

from flight_agent.config import TokenUsage


class LoopCheckResult(BaseModel):
    """Result from `LoopDetector.check()`."""

    signal: Literal["LOOP", "STALL"] | None = None
    reason_code: str | None = None
    detail: str = ""


class LoopDetector:
    """Sliding-window loop and stall detector (not provided by frameworks; built in Harness)."""

    def __init__(
        self,
        window: int = 6,
        repeat_k: int = 2,
        error_repeat_k: int = 3,
        stall_n: int = 5,
    ) -> None:
        self.window = window
        self.repeat_k = repeat_k
        self.error_repeat_k = error_repeat_k
        self.stall_n = stall_n
        self.recent_ok_actions: deque[tuple[str, str]] = deque(maxlen=window)
        self.recent_all_actions: deque[tuple[str, str]] = deque(maxlen=window)
        self.consecutive_error_sig: tuple[str, str] | None = None
        self.consecutive_error_count: int = 0
        self.last_progress: Any = None
        self.stall_count: int = 0

    def reset(self) -> None:
        self.recent_ok_actions.clear()
        self.recent_all_actions.clear()
        self.consecutive_error_sig = None
        self.consecutive_error_count = 0
        self.last_progress = None
        self.stall_count = 0

    @staticmethod
    def _canonical_args(args: dict[str, Any]) -> str:
        normalized: dict[str, Any] = {}
        for k, v in sorted(args.items()):
            normalized[k] = v.strip().upper() if isinstance(v, str) else v
        return json.dumps(normalized, sort_keys=True, ensure_ascii=False)

    @staticmethod
    def _parse_observation(observation: dict[str, Any] | str) -> dict[str, Any]:
        if isinstance(observation, dict):
            return observation
        try:
            parsed = json.loads(observation)
            return parsed if isinstance(parsed, dict) else {"raw": observation}
        except (TypeError, ValueError):
            return {"raw": str(observation)}

    def check(
        self,
        tool: str,
        args: dict[str, Any],
        observation: dict[str, Any] | str,
        progress: Any,
    ) -> LoopCheckResult:
        """Inspect a completed tool step for duplicate actions, repeated errors, or stalls."""
        obs = self._parse_observation(observation)
        obs_status = str(obs.get("status", "ok")).lower()
        obs_error = str(obs.get("error", obs.get("param", ""))).lower()
        fp = (tool, self._canonical_args(args))

        # 1. Track consecutive error observations (allows 1 transient retry, catches 3x timeout - Kết C)
        if obs_status in {"error", "invalid_param", "denied_by_harness"}:
            err_sig = (tool, f"{obs_status}:{obs_error}")
            if err_sig == self.consecutive_error_sig:
                self.consecutive_error_count += 1
            else:
                self.consecutive_error_sig = err_sig
                self.consecutive_error_count = 1

            self.recent_all_actions.append(fp)

            if self.consecutive_error_count >= self.error_repeat_k:
                return LoopCheckResult(
                    signal="LOOP",
                    reason_code="repeated_error_observation",
                    detail=(
                        f"Phát hiện lặp lỗi liên tiếp: tool `{tool}` trả về lỗi `{obs_status}:{obs_error}` "
                        f"{self.consecutive_error_count} lần liên tiếp."
                    ),
                )
            if self.recent_all_actions.count(fp) >= self.error_repeat_k:
                return LoopCheckResult(
                    signal="LOOP",
                    reason_code="duplicate_failed_action",
                    detail=(
                        f"Phát hiện lặp hành động lỗi: `{tool}({args})` bị gọi "
                        f"{self.recent_all_actions.count(fp)} lần trong cửa sổ {self.window} bước."
                    ),
                )
        else:
            # Non-error call resets consecutive error counter
            self.consecutive_error_sig = None
            self.consecutive_error_count = 0
            self.recent_all_actions.append(fp)

            # 2. Duplicate identical successful action in sliding window
            if self.recent_ok_actions.count(fp) + 1 >= self.repeat_k:
                return LoopCheckResult(
                    signal="LOOP",
                    reason_code="duplicate_action",
                    detail=(
                        f"Phát hiện gọi trùng hành động đã thành công: `{tool}({args})` "
                        f"xuất hiện {self.recent_ok_actions.count(fp) + 1} lần trong cửa sổ {self.window} bước."
                    ),
                )
            self.recent_ok_actions.append(fp)

        # 3. Stall detection: objective progress unchanged for `stall_n` steps
        if self.last_progress is not None and progress == self.last_progress:
            self.stall_count += 1
        else:
            self.stall_count = 0
            self.last_progress = progress

        if self.stall_count >= self.stall_n:
            return LoopCheckResult(
                signal="STALL",
                reason_code="no_progress_stall",
                detail=(
                    f"Phát hiện bế tắc (Stall): tiến triển bài toán đứng yên ở mức `{progress}` "
                    f"qua {self.stall_count} bước liên tiếp."
                ),
            )

        return LoopCheckResult(signal=None)


class BudgetLimits(BaseModel):
    """Four hard budget caps from Section 01.6: steps, tokens, time, and money."""

    max_steps: int = 12
    max_tokens: int = 40_000
    max_seconds: float = 120.0
    max_cost_usd: float = 0.25


class StepTokenPoint(BaseModel):
    """Per-LLM-call token point for plotting cumulative O(N^2) context growth."""

    step: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cumulative_tokens: int


class BudgetTracker:
    """Tracks steps, tokens, wall-clock duration, and estimated USD cost."""

    def __init__(
        self,
        limits: BudgetLimits | None = None,
        *,
        input_cost_per_1m_usd: float = 0.50,
        output_cost_per_1m_usd: float = 2.00,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.limits = limits or BudgetLimits()
        self.input_cost_per_1m_usd = input_cost_per_1m_usd
        self.output_cost_per_1m_usd = output_cost_per_1m_usd
        self._clock = clock_fn
        self._started_at: float = self._clock()
        self.llm_steps: int = 0
        self.tool_steps: int = 0
        self.total_usage: TokenUsage = TokenUsage()
        self.token_curve: list[StepTokenPoint] = []

    def reset(self) -> None:
        self._started_at = self._clock()
        self.llm_steps = 0
        self.tool_steps = 0
        self.total_usage = TokenUsage()
        self.token_curve = []

    @property
    def elapsed_seconds(self) -> float:
        return round(max(0.0, self._clock() - self._started_at), 3)

    @property
    def estimated_cost_usd(self) -> float:
        in_cost = (self.total_usage.input_tokens / 1_000_000) * self.input_cost_per_1m_usd
        out_cost = (self.total_usage.output_tokens / 1_000_000) * self.output_cost_per_1m_usd
        return round(in_cost + out_cost, 6)

    def record_llm_step(self, usage: TokenUsage) -> None:
        self.llm_steps += 1
        self.total_usage = self.total_usage + usage
        self.token_curve.append(
            StepTokenPoint(
                step=self.llm_steps,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                total_tokens=usage.total_tokens,
                cumulative_tokens=self.total_usage.total_tokens,
            )
        )

    def record_tool_step(self) -> None:
        self.tool_steps += 1

    def check_exceeded(self) -> str | None:
        """Check all 4 hard caps (MUST run LAST in the Harness checklist)."""
        if self.llm_steps >= self.limits.max_steps:
            return f"Chạm trần số vòng lặp (max_steps={self.limits.max_steps})."
        if self.total_usage.total_tokens >= self.limits.max_tokens:
            return (
                f"Chạm trần token ({self.total_usage.total_tokens:,} / {self.limits.max_tokens:,})."
            )
        if self.elapsed_seconds >= self.limits.max_seconds:
            return (
                f"Chạm trần thời gian ({self.elapsed_seconds:.1f}s / {self.limits.max_seconds:.1f}s)."
            )
        if self.estimated_cost_usd >= self.limits.max_cost_usd:
            return (
                f"Chạm trần chi phí (${self.estimated_cost_usd:.4f} / ${self.limits.max_cost_usd:.4f})."
            )
        return None
