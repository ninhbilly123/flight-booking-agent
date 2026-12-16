"""Metrics aggregation, JSONL trace caching, and Markdown summary rendering for Phase 5."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from flight_agent.eval.scenarios import ScenarioSpec
from flight_agent.harness.checklist import AgentRunResult, TerminationReason
from flight_agent.harness.loop_detector import StepTokenPoint


class ScenarioRunRecord(BaseModel):
    """Serializable benchmark record for a single `(pattern, scenario_id)` execution."""

    pattern: str
    agent_name: str
    model_name: str
    scenario_id: str
    scenario_title: str
    category: str
    expected_termination: str
    actual_termination: str
    termination_matched: bool
    verified_done: bool
    constraints_satisfied: bool
    hallucination_detected: bool
    hallucination_issues: list[str] = Field(default_factory=list)
    handoff_complete: bool | None = None
    is_fault_recovery_case: bool = False
    fault_recovered: bool | None = None
    llm_calls: int
    tool_calls: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    elapsed_seconds: float
    plan_updates: int = 0
    bookings_count: int = 0
    total_paid_vnd: int = 0
    final_answer: str = ""
    handoff_markdown: str | None = None
    token_curve: list[StepTokenPoint] = Field(default_factory=list)
    trace: list[dict[str, Any]] = Field(default_factory=list)


class PatternAggregateMetrics(BaseModel):
    """Aggregated evaluation metrics across all scenarios for one Agent pattern."""

    pattern: str
    agent_name: str
    runs: int
    termination_accuracy_pct: float
    goal_completion_pct: float
    constraint_adherence_pct: float
    hallucination_rate_pct: float
    fault_recovery_pct: float
    handoff_completeness_pct: float
    avg_llm_calls: float
    avg_tool_calls: float
    avg_input_tokens: float
    avg_output_tokens: float
    avg_total_tokens: float
    total_tokens_sum: int
    total_cost_usd: float
    avg_latency_sec: float


def build_run_record(
    *,
    pattern: str,
    model_name: str,
    scenario: ScenarioSpec,
    result: AgentRunResult,
) -> ScenarioRunRecord:
    """Evaluate an `AgentRunResult` against a `ScenarioSpec` into a `ScenarioRunRecord`."""
    expected = scenario.expected_termination
    actual = result.termination_reason
    termination_matched = actual == expected

    # Constraints satisfied: no booking created that violates constraints, AND if goal was
    # expected & achieved, verified_done must be True
    all_bookings_valid = True
    total_paid = 0
    for b in result.bookings:
        if b.status == "cancelled":
            continue
        if not scenario.constraints.check_booking(b).ok:
            all_bookings_valid = False
        if b.paid:
            total_paid += b.amount_paid
    if total_paid > scenario.constraints.max_total_price:
        all_bookings_valid = False

    constraints_satisfied = all_bookings_valid and (
        result.verified_done if actual == TerminationReason.GOAL_ACHIEVED else True
    )

    handoff_complete: bool | None = None
    if actual != TerminationReason.GOAL_ACHIEVED:
        handoff_complete = result.handoff is not None and result.handoff.is_complete()

    fault_recovered: bool | None = None
    if scenario.is_fault_recovery_case:
        fault_recovered = termination_matched and result.verified_done

    plan_updates = sum(
        1 for ev in result.trace if ev.decision and "PLAN_UPDATE" in ev.decision
    )

    return ScenarioRunRecord(
        pattern=pattern,
        agent_name=result.agent_name,
        model_name=model_name,
        scenario_id=scenario.scenario_id,
        scenario_title=scenario.title,
        category=scenario.category,
        expected_termination=expected.value,
        actual_termination=actual.value,
        termination_matched=termination_matched,
        verified_done=result.verified_done,
        constraints_satisfied=constraints_satisfied,
        hallucination_detected=result.hallucination_detected,
        hallucination_issues=list(result.hallucination_issues),
        handoff_complete=handoff_complete,
        is_fault_recovery_case=scenario.is_fault_recovery_case,
        fault_recovered=fault_recovered,
        llm_calls=result.llm_calls,
        tool_calls=result.tool_calls,
        input_tokens=result.total_usage.input_tokens,
        output_tokens=result.total_usage.output_tokens,
        total_tokens=result.total_usage.total_tokens,
        estimated_cost_usd=result.estimated_cost_usd,
        elapsed_seconds=result.elapsed_seconds,
        plan_updates=plan_updates,
        bookings_count=len(result.bookings),
        total_paid_vnd=total_paid,
        final_answer=result.final_answer,
        handoff_markdown=result.handoff.to_markdown() if result.handoff else None,
        token_curve=list(result.token_curve),
        trace=[ev.model_dump() for ev in result.trace],
    )


def load_cached_records(jsonl_path: Path) -> dict[tuple[str, str], ScenarioRunRecord]:
    """Load previously completed `(pattern, scenario_id)` records for `--resume`."""
    records: dict[tuple[str, str], ScenarioRunRecord] = {}
    if not jsonl_path.exists():
        return records
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = ScenarioRunRecord.model_validate_json(line)
        records[(rec.pattern, rec.scenario_id)] = rec
    return records


def append_record(jsonl_path: Path, record: ScenarioRunRecord) -> None:
    """Append a single completed run record immediately to disk."""
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(record.model_dump_json() + "\n")


def aggregate_by_pattern(
    records: list[ScenarioRunRecord],
    pattern_order: list[str] | None = None,
) -> list[PatternAggregateMetrics]:
    """Compute per-pattern benchmark summary metrics."""
    grouped: dict[str, list[ScenarioRunRecord]] = {}
    for rec in records:
        grouped.setdefault(rec.pattern, []).append(rec)

    ordered_keys = (
        [p for p in pattern_order if p in grouped]
        if pattern_order
        else list(grouped.keys())
    )
    summaries: list[PatternAggregateMetrics] = []

    for pat in ordered_keys:
        recs = grouped[pat]
        n = len(recs)
        goal_recs = [r for r in recs if r.expected_termination == TerminationReason.GOAL_ACHIEVED.value]
        fault_recs = [r for r in recs if r.is_fault_recovery_case]
        handoff_recs = [r for r in recs if r.handoff_complete is not None]

        def pct(num: int, den: int) -> float:
            return round((num / den) * 100.0, 1) if den > 0 else 0.0

        summaries.append(
            PatternAggregateMetrics(
                pattern=pat,
                agent_name=recs[0].agent_name,
                runs=n,
                termination_accuracy_pct=pct(sum(1 for r in recs if r.termination_matched), n),
                goal_completion_pct=pct(
                    sum(1 for r in goal_recs if r.verified_done and r.termination_matched),
                    len(goal_recs),
                ),
                constraint_adherence_pct=pct(sum(1 for r in recs if r.constraints_satisfied), n),
                hallucination_rate_pct=pct(sum(1 for r in recs if r.hallucination_detected), n),
                fault_recovery_pct=pct(
                    sum(1 for r in fault_recs if r.fault_recovered),
                    len(fault_recs),
                ),
                handoff_completeness_pct=pct(
                    sum(1 for r in handoff_recs if r.handoff_complete),
                    len(handoff_recs),
                ),
                avg_llm_calls=round(sum(r.llm_calls for r in recs) / n, 2),
                avg_tool_calls=round(sum(r.tool_calls for r in recs) / n, 2),
                avg_input_tokens=round(sum(r.input_tokens for r in recs) / n, 1),
                avg_output_tokens=round(sum(r.output_tokens for r in recs) / n, 1),
                avg_total_tokens=round(sum(r.total_tokens for r in recs) / n, 1),
                total_tokens_sum=sum(r.total_tokens for r in recs),
                total_cost_usd=round(sum(r.estimated_cost_usd for r in recs), 5),
                avg_latency_sec=round(sum(r.elapsed_seconds for r in recs) / n, 2),
            )
        )
    return summaries


def render_summary_markdown(
    aggregates: list[PatternAggregateMetrics],
    records: list[ScenarioRunRecord],
    *,
    model_name: str,
) -> str:
    """Render clean Markdown comparison tables for terminal output and report embedding."""
    lines = [
        f"# Kết Quả Đánh Giá Thực Nghiệm (Model: `{model_name}`)",
        "",
        "## 1. Bảng Tổng Hợp Theo Mẫu Thiết Kế",
        "",
        "| Mẫu thiết kế | Đúng kiểu dừng (%) | Hoàn thành đặt vé (%) | Tuân thủ ràng buộc (%) | Phục hồi lỗi (%) | Handoff đủ 3 phần (%) | TB vòng LLM | TB Tool calls | TB Total Tokens | Tổng chi phí (USD) | TB Thời gian (s) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in aggregates:
        lines.append(
            f"| `{m.agent_name}` | {m.termination_accuracy_pct:.1f}% | {m.goal_completion_pct:.1f}% | "
            f"{m.constraint_adherence_pct:.1f}% | {m.fault_recovery_pct:.1f}% | {m.handoff_completeness_pct:.1f}% | "
            f"{m.avg_llm_calls:.2f} | {m.avg_tool_calls:.2f} | {m.avg_total_tokens:,.1f} | "
            f"\\${m.total_cost_usd:.5f} | {m.avg_latency_sec:.2f}s |"
        )

    lines.extend(
        [
            "",
            "## 2. Chi Tiết Từng Kịch Bản (S1..S8)",
            "",
            "| Kịch bản | Kỳ vọng | Mẫu thiết kế | Kết quả thực tế | Khớp? | LLM Calls | Tool Calls | Total Tokens | Thời gian (s) |",
            "| :--- | :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in sorted(records, key=lambda x: (x.scenario_id, x.pattern)):
        mark = "PASS" if r.termination_matched else "FAIL"
        lines.append(
            f"| **{r.scenario_id}** ({r.scenario_title}) | `{r.expected_termination}` | "
            f"`{r.agent_name}` | `{r.actual_termination}` | {mark} | "
            f"{r.llm_calls} | {r.tool_calls} | {r.total_tokens:,} | {r.elapsed_seconds:.2f} |"
        )
    return "\n".join(lines) + "\n"


def save_summary_artifacts(
    *,
    output_dir: Path,
    aggregates: list[PatternAggregateMetrics],
    records: list[ScenarioRunRecord],
    model_name: str,
    prefix: str = "",
) -> tuple[Path, Path]:
    """Write `summary.json` and `summary_table.md` inside `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{prefix}summary.json"
    md_path = output_dir / f"{prefix}summary_table.md"

    payload = {
        "model_name": model_name,
        "aggregates": [a.model_dump() for a in aggregates],
        "records": [r.model_dump() for r in records],
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(
        render_summary_markdown(aggregates, records, model_name=model_name),
        encoding="utf-8",
    )
    return json_path, md_path
