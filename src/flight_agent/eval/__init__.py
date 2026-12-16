"""Evaluation benchmark scenarios and metrics collection."""

from flight_agent.eval.metrics import (
    PatternAggregateMetrics,
    ScenarioRunRecord,
    aggregate_by_pattern,
    append_record,
    build_run_record,
    load_cached_records,
    render_summary_markdown,
    save_summary_artifacts,
)
from flight_agent.eval.scenarios import (
    SCENARIO_MAP,
    SCENARIOS,
    ScenarioSpec,
    build_mock_script_for_scenario,
    get_scenario,
)

__all__ = [
    "PatternAggregateMetrics",
    "SCENARIOS",
    "SCENARIO_MAP",
    "ScenarioRunRecord",
    "ScenarioSpec",
    "aggregate_by_pattern",
    "append_record",
    "build_mock_script_for_scenario",
    "build_run_record",
    "get_scenario",
    "load_cached_records",
    "render_summary_markdown",
    "save_summary_artifacts",
]
