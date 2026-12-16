"""Unit tests for Phase 5 evaluation scenarios, metrics aggregation, and resume cache."""

from __future__ import annotations

from pathlib import Path

from evaluate import run_benchmark_suite
from flight_agent.eval import SCENARIOS, aggregate_by_pattern, get_scenario


def test_eight_scenarios_cover_all_expected_categories() -> None:
    assert [s.scenario_id for s in SCENARIOS] == ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"]
    assert get_scenario("S8").constraints.is_round_trip is True
    assert get_scenario("S4").expected_termination.value == "NEED_HUMAN"
    assert get_scenario("S6").expected_termination.value == "LOOP_DETECTED"
    assert get_scenario("S7").expected_termination.value == "STALL_DETECTED"


def test_mock_benchmark_suite_and_resume_cache(tmp_path: Path) -> None:
    records, json_path, md_path = run_benchmark_suite(
        patterns=["react", "plan", "hybrid", "scratch"],
        scenarios=list(SCENARIOS),
        mock=True,
        resume=False,
        delay_seconds=0.0,
        output_dir=tmp_path,
    )
    assert len(records) == 32
    assert json_path.exists()
    assert md_path.exists()

    agg = {m.pattern: m for m in aggregate_by_pattern(records)}
    assert agg["react"].termination_accuracy_pct == 100.0
    assert agg["hybrid"].termination_accuracy_pct == 100.0
    assert agg["scratch"].termination_accuracy_pct == 100.0
    # Plan-then-Execute fails on dynamic fault-recovery scenarios (S2, S5, S8)
    assert agg["plan"].fault_recovery_pct == 0.0
    assert agg["plan"].constraint_adherence_pct == 100.0

    # Resume reuses cached JSONL records without duplicating lines
    resumed, _, _ = run_benchmark_suite(
        patterns=["react", "plan", "hybrid", "scratch"],
        scenarios=list(SCENARIOS),
        mock=True,
        resume=True,
        delay_seconds=0.0,
        output_dir=tmp_path,
    )
    assert len(resumed) == 32
    lines = (tmp_path / "mock_raw_traces.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 32
