"""Benchmark runner for Requirement 3: Empirically evaluate Agent design patterns on S1..S8.

Examples:
    # Fast offline pipeline test (0 token cost)
    uv run python evaluate.py --mock

    # Full live benchmark on configured model (gpt-6-luna) with resume & trace caching
    uv run python evaluate.py --resume

    # Run specific patterns or scenarios
    uv run python evaluate.py --patterns react,plan,hybrid --scenarios S1,S2,S4,S8 --resume
"""

from __future__ import annotations

import argparse
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Literal

from flight_agent.agents import (
    HybridPlanReActAgent,
    PlanThenExecuteAgent,
    ReActLangChainAgent,
    ReActScratchAgent,
)
from flight_agent.config import LLMSettings, create_chat_model
from flight_agent.eval import (
    SCENARIOS,
    ScenarioRunRecord,
    ScenarioSpec,
    aggregate_by_pattern,
    append_record,
    build_mock_script_for_scenario,
    build_run_record,
    get_scenario,
    load_cached_records,
    render_summary_markdown,
    save_summary_artifacts,
)
from flight_agent.harness import (
    BudgetLimits,
    FlightHarness,
    PermissionGate,
    PermissionPolicy,
    PolicyApprover,
)

PatternName = Literal["react", "plan", "hybrid", "scratch"]
DEFAULT_PATTERNS: list[PatternName] = ["react", "plan", "hybrid", "scratch"]
RESULTS_DIR = Path(__file__).resolve().parent / "reports" / "results"


def run_single_benchmark(
    pattern: PatternName,
    scenario: ScenarioSpec,
    *,
    mock: bool = False,
    settings: LLMSettings | None = None,
) -> ScenarioRunRecord:
    """Execute one `(pattern, scenario)` pair in a fresh sandbox and return its record."""
    sandbox = scenario.sandbox_factory()
    gate = PermissionGate(
        policy=PermissionPolicy(
            auto_approve_max_price=scenario.auto_approve_max_price,
            require_approval_for_non_refundable=scenario.require_approval_for_non_refundable,
        ),
        approver=PolicyApprover(mode="stop_for_human"),
    )
    harness = FlightHarness(
        sandbox,
        scenario.constraints,
        permission_gate=gate,
        budget_limits=BudgetLimits(
            max_steps=scenario.max_steps,
            max_tokens=80_000,
            max_seconds=600.0,
            max_cost_usd=1.0,
        ),
    )

    if mock:
        model = create_chat_model(
            mock=True,
            mock_responses=build_mock_script_for_scenario(scenario.scenario_id, pattern),
        )
        model_name = "mock-deterministic"
    else:
        cfg = settings or LLMSettings.from_env(require_key=True)
        model = create_chat_model(settings=cfg, mock=False)
        model_name = cfg.model

    if pattern == "scratch":
        agent = ReActScratchAgent(model, harness)
    elif pattern == "react":
        agent = ReActLangChainAgent(model, harness)
    elif pattern == "plan":
        agent = PlanThenExecuteAgent(model, harness)
    elif pattern == "hybrid":
        agent = HybridPlanReActAgent(model, harness)
    else:
        raise ValueError(f"Unsupported pattern: {pattern}")

    result = agent.run(scenario.goal, scenario_id=scenario.scenario_id)
    return build_run_record(
        pattern=pattern,
        model_name=model_name,
        scenario=scenario,
        result=result,
    )


def run_benchmark_suite(
    *,
    patterns: list[PatternName],
    scenarios: list[ScenarioSpec],
    mock: bool = False,
    resume: bool = False,
    delay_seconds: float = 0.0,
    workers: int = 1,
    output_dir: Path = RESULTS_DIR,
) -> tuple[list[ScenarioRunRecord], Path, Path]:
    """Run all `(pattern, scenario)` pairs with optional thread-pool concurrency & JSONL caching."""
    prefix = "mock_" if mock else ""
    jsonl_path = output_dir / f"{prefix}raw_traces.jsonl"

    settings = None if mock else LLMSettings.from_env(require_key=True)
    model_name = "mock-deterministic" if mock else (settings.model if settings else "unknown")

    cached: dict[tuple[str, str], ScenarioRunRecord] = {}
    if resume:
        cached = load_cached_records(jsonl_path)
    elif jsonl_path.exists():
        jsonl_path.unlink()

    jobs: list[tuple[PatternName, ScenarioSpec]] = [
        (pat, scenario) for scenario in scenarios for pat in patterns
    ]
    total_jobs = len(jobs)
    records_by_key: dict[tuple[str, str], ScenarioRunRecord] = {}
    pending_jobs: list[tuple[PatternName, ScenarioSpec]] = []

    done_counter = 0
    for pat, scenario in jobs:
        key = (pat, scenario.scenario_id)
        if resume and key in cached:
            done_counter += 1
            rec = cached[key]
            records_by_key[key] = rec
            print(
                f"[{done_counter:02d}/{total_jobs:02d}] CACHED  {scenario.scenario_id} | "
                f"{pat:<7} -> {rec.actual_termination:<15} "
                f"({'PASS' if rec.termination_matched else 'FAIL'}) "
                f"llm={rec.llm_calls} tok={rec.total_tokens:,}",
                flush=True,
            )
        else:
            pending_jobs.append((pat, scenario))

    io_lock = threading.Lock()

    def _run_job(pat: PatternName, scenario: ScenarioSpec) -> ScenarioRunRecord:
        rec = run_single_benchmark(pat, scenario, mock=mock, settings=settings)
        if not mock and delay_seconds > 0:
            time.sleep(delay_seconds)
        return rec

    if pending_jobs:
        effective_workers = max(1, min(workers, len(pending_jobs)))
        if effective_workers == 1:
            for pat, scenario in pending_jobs:
                done_counter += 1
                print(
                    f"[{done_counter:02d}/{total_jobs:02d}] RUNNING {scenario.scenario_id} | {pat:<7} ...",
                    end=" ",
                    flush=True,
                )
                rec = _run_job(pat, scenario)
                append_record(jsonl_path, rec)
                records_by_key[(pat, scenario.scenario_id)] = rec
                print(
                    f"-> {rec.actual_termination:<15} "
                    f"({'PASS' if rec.termination_matched else 'FAIL'}) | "
                    f"llm={rec.llm_calls} tool={rec.tool_calls} "
                    f"tok={rec.total_tokens:,} ({rec.elapsed_seconds:.2f}s)",
                    flush=True,
                )
        else:
            with ThreadPoolExecutor(max_workers=effective_workers) as pool:
                future_to_key = {
                    pool.submit(_run_job, pat, scenario): (pat, scenario)
                    for pat, scenario in pending_jobs
                }
                for fut in as_completed(future_to_key):
                    pat, scenario = future_to_key[fut]
                    rec = fut.result()
                    with io_lock:
                        done_counter += 1
                        append_record(jsonl_path, rec)
                        records_by_key[(pat, scenario.scenario_id)] = rec
                        print(
                            f"[{done_counter:02d}/{total_jobs:02d}] DONE    {scenario.scenario_id} | "
                            f"{pat:<7} -> {rec.actual_termination:<15} "
                            f"({'PASS' if rec.termination_matched else 'FAIL'}) | "
                            f"llm={rec.llm_calls} tool={rec.tool_calls} "
                            f"tok={rec.total_tokens:,} ({rec.elapsed_seconds:.2f}s)",
                            flush=True,
                        )

    all_records = [records_by_key[(pat, sc.scenario_id)] for sc in scenarios for pat in patterns]
    aggregates = aggregate_by_pattern(all_records, pattern_order=list(patterns))
    json_path, md_path = save_summary_artifacts(
        output_dir=output_dir,
        aggregates=aggregates,
        records=all_records,
        model_name=model_name,
        prefix=prefix,
    )
    print("\n" + render_summary_markdown(aggregates, all_records, model_name=model_name))
    print(f"Saved traces : {jsonl_path}")
    print(f"Saved JSON   : {json_path}")
    print(f"Saved table  : {md_path}")
    return all_records, json_path, md_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BTVN#3 Benchmark Suite (S1..S8)")
    parser.add_argument(
        "--patterns",
        type=str,
        default="react,plan,hybrid,scratch",
        help="Danh sách mẫu chạy, cách nhau bằng dấu phẩy (react,plan,hybrid,scratch).",
    )
    parser.add_argument(
        "--scenarios",
        type=str,
        default="all",
        help="Danh sách kịch bản (all hoặc S1,S2,S4,...).",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Chạy chế độ offline mock để kiểm tra pipeline tính điểm.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Bỏ qua các cặp (pattern, scenario) đã có trong raw_traces.jsonl.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.2,
        help="Độ trễ nghỉ (giây) giữa các lượt chạy API thật để tránh rate limit.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Số luồng chạy song song (mặc định 1; có thể đặt 4-6 khi chạy API ổn định).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    patterns: list[PatternName] = [
        p.strip() for p in args.patterns.split(",") if p.strip()
    ]  # type: ignore[assignment]
    if args.scenarios.strip().lower() == "all":
        scenarios = list(SCENARIOS)
    else:
        scenarios = [get_scenario(s.strip()) for s in args.scenarios.split(",") if s.strip()]

    run_benchmark_suite(
        patterns=patterns,
        scenarios=scenarios,
        mock=args.mock,
        resume=args.resume,
        delay_seconds=args.delay,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
