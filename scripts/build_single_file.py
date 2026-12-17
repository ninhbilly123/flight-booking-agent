"""Bundle the modular `flight_agent` package + `main.py` into a single standalone `.py` submission file.

Usage:
    uv run python scripts/build_single_file.py

Output:
    submission/btvn3_flight_agent_submission.py
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "flight_agent"
OUT_FILE = ROOT / "submission" / "btvn3_flight_agent_submission.py"

# Strict topological dependency order
MODULE_ORDER: list[tuple[str, Path]] = [
    ("config.py", SRC / "config.py"),
    ("sandbox.py", SRC / "sandbox.py"),
    ("tools.py", SRC / "tools.py"),
    ("harness/constraints.py", SRC / "harness" / "constraints.py"),
    ("harness/sensors.py", SRC / "harness" / "sensors.py"),
    ("harness/permissions.py", SRC / "harness" / "permissions.py"),
    ("harness/loop_detector.py", SRC / "harness" / "loop_detector.py"),
    ("harness/handoff.py", SRC / "harness" / "handoff.py"),
    ("harness/checklist.py", SRC / "harness" / "checklist.py"),
    ("agents/prompts.py", SRC / "agents" / "prompts.py"),
    ("agents/react_scratch.py", SRC / "agents" / "react_scratch.py"),
    ("agents/middleware.py", SRC / "agents" / "middleware.py"),
    ("agents/react_langchain.py", SRC / "agents" / "react_langchain.py"),
    ("agents/plan_execute.py", SRC / "agents" / "plan_execute.py"),
    ("agents/hybrid_agent.py", SRC / "agents" / "hybrid_agent.py"),
    ("main.py", ROOT / "main.py"),
]


def _strip_internal_and_future_imports(source: str) -> str:
    """Remove `from __future__` and internal `flight_agent.*` imports cleanly using AST line spans."""
    tree = ast.parse(source)
    skip_lines: set[int] = set()

    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "__future__" or mod == "flight_agent" or mod.startswith("flight_agent."):
                end_line = node.end_lineno or node.lineno
                skip_lines.update(range(node.lineno, end_line + 1))
        elif isinstance(node, ast.Import):
            if all(alias.name.startswith("flight_agent") for alias in node.names):
                end_line = node.end_lineno or node.lineno
                skip_lines.update(range(node.lineno, end_line + 1))

    lines = source.splitlines()
    kept = [line for idx, line in enumerate(lines, start=1) if idx not in skip_lines]
    return "\n".join(kept).strip()


def build_single_file() -> Path:
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    header = (
        '"""BTVN#3 Standalone Submission — Flight Booking Agent (LangChain 1.x + From Scratch).\n\n'
        "Sinh viên thực hiện: Phạm An Ninh — MSSV: 23120314\n"
        "Môn học: Agentic Engineering (SE373) — Khoa CNTT, ĐH KHTN ĐHQG-HCM\n\n"
        "Auto-generated from modular source in `src/flight_agent/` + `main.py`.\n"
        "Run offline demo: `uv run python submission/btvn3_flight_agent_submission.py --mock --pattern all`\n"
        '"""\n\n'
        "from __future__ import annotations\n"
    )

    sections = [header]
    for label, path in MODULE_ORDER:
        raw = path.read_text(encoding="utf-8")
        cleaned = _strip_internal_and_future_imports(raw)
        banner = f"\n# {'=' * 74}\n# MODULE: {label}\n# {'=' * 74}\n\n"
        sections.append(banner + cleaned + "\n")

    bundle = "\n".join(sections)
    # Syntax verification via AST before writing
    ast.parse(bundle)
    OUT_FILE.write_text(bundle, encoding="utf-8")
    print(f"Built standalone submission file: {OUT_FILE} ({len(bundle.splitlines())} lines)")
    return OUT_FILE


if __name__ == "__main__":
    build_single_file()
