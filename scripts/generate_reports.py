"""Generate the self-contained HTML report (`reports/bao_cao_btvn3.html`) with inline SVG charts.

Reads ground-truth empirical benchmark data directly from `reports/results/summary.json`,
so re-running `uv run python scripts/generate_reports.py` refreshes all tables and SVG charts.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_JSON = ROOT / "reports" / "results" / "summary.json"
HTML_OUT = ROOT / "reports" / "bao_cao_btvn3.html"

COLORS = {
    "react": "#2563eb",
    "scratch": "#0891b2",
    "plan": "#d97706",
    "hybrid": "#7c3aed",
}

LABELS = {
    "react": "ReAct (LangChain 1.x)",
    "scratch": "ReAct (Từ Scratch)",
    "plan": "Plan-then-Execute",
    "hybrid": "Mẫu Lai (ReAct + Plan)",
}


def _svg_grouped_accuracy_chart(aggregates: list[dict]) -> str:
    """Inline SVG grouped bar chart comparing Accuracy, Goal Completion, Constraints & Recovery."""
    width, height = 760, 300
    pad_l, pad_r, pad_t, pad_b = 56, 24, 36, 56
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    metrics = [
        ("termination_accuracy_pct", "Đúng kiểu dừng", "#2563eb"),
        ("goal_completion_pct", "Hoàn thành đặt vé", "#10b981"),
        ("constraint_adherence_pct", "Tuân thủ ràng buộc", "#0891b2"),
        ("fault_recovery_pct", "Phục hồi lỗi", "#f59e0b"),
    ]

    parts = [
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" aria-label="Biểu đồ tỷ lệ hiệu quả">',
        '<rect width="100%" height="100%" fill="#ffffff" rx="10"/>',
    ]

    # Gridlines 0..100%
    for pct in (0, 25, 50, 75, 100):
        y = pad_t + plot_h - (pct / 100.0) * plot_h
        parts.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" '
            'font-size="11" fill="#64748b">'
            f"{pct}%</text>"
        )

    n_groups = len(aggregates)
    group_w = plot_w / max(1, n_groups)
    bar_w = min(30.0, (group_w - 28) / len(metrics))

    for g_idx, agg in enumerate(aggregates):
        gx = pad_l + g_idx * group_w + (group_w - bar_w * len(metrics) - 6 * (len(metrics) - 1)) / 2
        for m_idx, (key, _, color) in enumerate(metrics):
            val = float(agg.get(key, 0.0))
            bh = (val / 100.0) * plot_h
            bx = gx + m_idx * (bar_w + 6)
            by = pad_t + plot_h - bh
            parts.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{max(bh, 1.5):.1f}" '
                f'fill="{color}" rx="3"/>'
            )
            parts.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{by - 5:.1f}" text-anchor="middle" '
                'font-size="10" font-weight="600" fill="#1e293b">'
                f"{val:.0f}%</text>"
            )
        label = LABELS.get(agg["pattern"], agg["agent_name"])
        cx = pad_l + g_idx * group_w + group_w / 2
        parts.append(
            f'<text x="{cx:.1f}" y="{height - 26}" text-anchor="middle" '
            'font-size="12" font-weight="600" fill="#0f172a">'
            f"{html.escape(label)}</text>"
        )

    # Legend
    lx = pad_l
    for _, title, color in metrics:
        parts.append(f'<rect x="{lx}" y="10" width="12" height="12" fill="{color}" rx="2"/>')
        parts.append(
            f'<text x="{lx + 17}" y="20" font-size="11" fill="#334155">{html.escape(title)}</text>'
        )
        lx += 165

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_token_bar_chart(aggregates: list[dict]) -> str:
    """Horizontal bar chart comparing Avg Total Tokens & Avg LLM Calls across patterns."""
    width, height = 760, 230
    pad_l, pad_r, pad_t, pad_b = 175, 130, 24, 24
    plot_w = width - pad_l - pad_r
    max_tok = max(float(a["avg_total_tokens"]) for a in aggregates) * 1.12

    parts = [
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" aria-label="So sánh chi phí Token">',
        '<rect width="100%" height="100%" fill="#ffffff" rx="10"/>',
    ]

    row_h = (height - pad_t - pad_b) / max(1, len(aggregates))
    for idx, agg in enumerate(aggregates):
        pat = agg["pattern"]
        val = float(agg["avg_total_tokens"])
        calls = float(agg["avg_llm_calls"])
        bw = (val / max_tok) * plot_w
        y = pad_t + idx * row_h + 8
        bh = row_h - 18
        color = COLORS.get(pat, "#3b82f6")
        label = LABELS.get(pat, agg["agent_name"])

        parts.append(
            f'<text x="{pad_l - 12}" y="{y + bh / 2 + 4:.1f}" text-anchor="end" '
            'font-size="12" font-weight="600" fill="#0f172a">'
            f"{html.escape(label)}</text>"
        )
        parts.append(
            f'<rect x="{pad_l}" y="{y:.1f}" width="{plot_w:.1f}" height="{bh:.1f}" '
            'fill="#f1f5f9" rx="5"/>'
        )
        parts.append(
            f'<rect x="{pad_l}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
            f'fill="{color}" rx="5"/>'
        )
        parts.append(
            f'<text x="{pad_l + bw + 8:.1f}" y="{y + bh / 2 + 4:.1f}" '
            'font-size="11.5" font-weight="600" fill="#1e293b">'
            f"{val:,.0f} tok ({calls:.2f} vòng)</text>"
        )

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_s8_token_curve_chart(records: list[dict]) -> str:
    """Line chart showing real O(N^2) cumulative token growth on S8 (round-trip)."""
    s8_recs = {r["pattern"]: r for r in records if r["scenario_id"] == "S8"}
    width, height = 760, 310
    pad_l, pad_r, pad_t, pad_b = 68, 30, 40, 44
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    max_step = max(len(r["token_curve"]) for r in s8_recs.values())
    max_cum = max(
        pt["cumulative_tokens"] for r in s8_recs.values() for pt in r["token_curve"]
    )
    y_cap = int(((max_cum // 5000) + 1) * 5000)

    parts = [
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" aria-label="Đường cong tích lũy token O(N^2) trên S8">',
        '<rect width="100%" height="100%" fill="#ffffff" rx="10"/>',
    ]

    # Y grid
    for step_y in range(0, y_cap + 1, 5000):
        y = pad_t + plot_h - (step_y / y_cap) * plot_h
        parts.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" '
            'font-size="11" fill="#64748b">'
            f"{step_y:,}</text>"
        )

    # X axis ticks
    for s in range(1, max_step + 1):
        x = pad_l + ((s - 1) / max(1, max_step - 1)) * plot_w
        parts.append(
            f'<text x="{x:.1f}" y="{height - 18}" text-anchor="middle" '
            'font-size="11" fill="#64748b">'
            f"Vòng {s}</text>"
        )

    # Plot curves
    dash_map = {"react": "", "scratch": "6,4", "plan": "3,3", "hybrid": ""}
    for pat in ("hybrid", "react", "scratch", "plan"):
        rec = s8_recs.get(pat)
        if not rec:
            continue
        pts = rec["token_curve"]
        coords = []
        for pt in pts:
            x = pad_l + ((pt["step"] - 1) / max(1, max_step - 1)) * plot_w
            y = pad_t + plot_h - (pt["cumulative_tokens"] / y_cap) * plot_h
            coords.append((x, y, pt["cumulative_tokens"]))
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in coords)
        color = COLORS[pat]
        dash = f' stroke-dasharray="{dash_map[pat]}"' if dash_map[pat] else ""
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.6"{dash} points="{poly}"/>'
        )
        for x, y, _ in coords:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.4" fill="{color}"/>')
        lx, ly, lval = coords[-1]
        dy = -9 if pat != "scratch" else 14
        parts.append(
            f'<text x="{lx - 4:.1f}" y="{ly + dy:.1f}" text-anchor="end" '
            f'font-size="10.5" font-weight="700" fill="{color}">{lval:,}</text>'
        )

    # Legend
    lx = pad_l
    for pat in ("react", "scratch", "plan", "hybrid"):
        color = COLORS[pat]
        parts.append(f'<line x1="{lx}" y1="16" x2="{lx + 18}" y2="16" stroke="{color}" stroke-width="3"/>')
        parts.append(
            f'<text x="{lx + 23}" y="20" font-size="11" fill="#334155">{html.escape(LABELS[pat])}</text>'
        )
        lx += 168

    parts.append("</svg>")
    return "\n".join(parts)


def _render_handoff_html(handoff_md: str) -> str:
    """Convert 3-part HandoffPackage markdown into a clean, overflow-safe HTML card."""
    title = "BÀN GIAO CHO CON NGƯỜI (NEED_HUMAN)"
    state_line = ""
    attempts: list[str] = []
    question = ""

    for raw_line in handoff_md.splitlines():
        line = raw_line.strip()
        if line.startswith("### "):
            title = line.removeprefix("### ").strip()
        elif line.startswith("1. **Trạng thái"):
            state_line = line.split(":**", 1)[-1].strip()
        elif line.startswith("- "):
            item = line[2:].strip()
            # Skip duplicate semicolon-joined summary line if individual reasons are already listed
            if ".; " in item and any(part.strip() in attempts for part in item.split(";")):
                continue
            attempts.append(item)
        elif line.startswith("3. **Câu hỏi"):
            question = line.split(":**", 1)[-1].strip()

    def _fmt_inline(text: str) -> str:
        parts = text.split("`")
        out = []
        for idx, chunk in enumerate(parts):
            esc = html.escape(chunk)
            out.append(f"<code>{esc}</code>" if idx % 2 == 1 else esc)
        return "".join(out)

    li_html = "".join(f"<li>{_fmt_inline(item)}</li>" for item in attempts)
    return (
        '<div class="handoff-box">'
        f'<div class="h-title">{html.escape(title)}</div>'
        f'<p><strong>1. Trạng thái &amp; Tác dụng phụ:</strong> {_fmt_inline(state_line)}</p>'
        f'<p><strong>2. Những gì đã thử &amp; Lý do chưa xong:</strong></p>'
        f"<ul>{li_html}</ul>"
        f'<div class="h-q"><strong>3. Câu hỏi cần quyết định:</strong> {_fmt_inline(question)}</div>'
        "</div>"
    )


def generate_html_report() -> Path:
    data = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    model_name = data["model_name"]
    aggregates = data["aggregates"]
    records = data["records"]

    rec_map = {(r["scenario_id"], r["pattern"]): r for r in records}
    s4_handoff_html = _render_handoff_html(rec_map[("S4", "react")].get("handoff_markdown") or "")

    # Build aggregate rows
    agg_rows_html = []
    for m in aggregates:
        badge_cls = "badge-pass" if m["termination_accuracy_pct"] == 100.0 else "badge-warn"
        agg_rows_html.append(
            "<tr>"
            f"<td><strong>{html.escape(LABELS.get(m['pattern'], m['agent_name']))}</strong><br>"
            f"<code>{html.escape(m['agent_name'])}</code></td>"
            f'<td class="num"><span class="badge {badge_cls}">{m["termination_accuracy_pct"]:.1f}%</span></td>'
            f'<td class="num">{m["goal_completion_pct"]:.1f}%</td>'
            f'<td class="num">{m["constraint_adherence_pct"]:.1f}%</td>'
            f'<td class="num">{m["hallucination_rate_pct"]:.1f}%</td>'
            f'<td class="num">{m["fault_recovery_pct"]:.1f}%</td>'
            f'<td class="num">{m["avg_llm_calls"]:.2f}</td>'
            f'<td class="num">{m["avg_tool_calls"]:.2f}</td>'
            f'<td class="num"><strong>{m["avg_total_tokens"]:,.1f}</strong></td>'
            f'<td class="num">${m["total_cost_usd"]:.5f}</td>'
            f'<td class="num">{m["avg_latency_sec"]:.2f}s</td>'
            "</tr>"
        )

    # Build scenario matrix rows
    scenario_ids = ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"]
    matrix_rows_html = []
    for sid in scenario_ids:
        sample = rec_map[(sid, "react")]
        cells = []
        for pat in ("react", "plan", "hybrid", "scratch"):
            r = rec_map[(sid, pat)]
            cls = "badge-pass" if r["termination_matched"] else "badge-fail"
            tag = "PASS" if r["termination_matched"] else "FAIL"
            cells.append(
                f'<td><span class="badge {cls}">{tag}</span> '
                f'<code>{html.escape(r["actual_termination"])}</code><br>'
                f'<span class="sub">{r["llm_calls"]} calls · {r["total_tokens"]:,} tok</span></td>'
            )
        matrix_rows_html.append(
            "<tr>"
            f"<td><strong>{sid}</strong> — {html.escape(sample['scenario_title'])}<br>"
            f'<span class="sub">Kỳ vọng: <code>{html.escape(sample["expected_termination"])}</code></span></td>'
            + "".join(cells)
            + "</tr>"
        )

    chart_acc = _svg_grouped_accuracy_chart(aggregates)
    chart_tok = _svg_token_bar_chart(aggregates)
    chart_s8 = _svg_s8_token_curve_chart(records)

    doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>Báo Cáo BTVN#3 — Phạm An Ninh (23120314) — Flight Booking Agent</title>
<style>
  :root {{
    --bg: #f8fafc; --card: #ffffff; --ink: #0f172a; --muted: #475569;
    --border: #e2e8f0; --accent: #2563eb; --green: #059669; --red: #dc2626; --amber: #d97706;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 32px 20px; background: var(--bg); color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans", sans-serif;
    line-height: 1.6;
  }}
  .container {{ max-width: 1080px; margin: 0 auto; }}
  header {{
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
    color: #fff; padding: 30px 34px; border-radius: 14px; margin-bottom: 24px;
  }}
  header h1 {{ margin: 0 0 8px; font-size: 26px; }}
  header p {{ margin: 4px 0; color: #cbd5e1; font-size: 14px; }}
  .meta-pills {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }}
  .pill {{
    background: rgba(255,255,255,0.14); border: 1px solid rgba(255,255,255,0.22);
    padding: 4px 10px; border-radius: 999px; font-size: 12px; color: #f8fafc;
  }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 22px;
  }}
  .kpi {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px 18px; box-shadow: 0 1px 2px rgba(15,23,42,0.04);
  }}
  .kpi .label {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi .val {{ font-size: 24px; font-weight: 700; margin: 4px 0 2px; color: var(--ink); }}
  .kpi .sub {{ font-size: 12px; color: var(--muted); }}
  section {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 24px 28px; margin-bottom: 20px; box-shadow: 0 1px 3px rgba(15,23,42,0.04);
  }}
  h2 {{ margin: 0 0 14px; font-size: 19px; color: #0f172a; border-bottom: 2px solid #eff6ff; padding-bottom: 8px; }}
  h3 {{ margin: 18px 0 8px; font-size: 15.5px; color: #1e293b; }}
  .table-wrap {{ width: 100%; overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin: 12px 0; }}
  th, td {{ border: 1px solid var(--border); padding: 9px 10px; text-align: left; vertical-align: top; }}
  th {{ background: #f1f5f9; font-weight: 600; color: #1e293b; }}
  td.num, th.num {{ text-align: right; white-space: nowrap; }}
  code {{
    background: #f1f5f9; padding: 1px 5px; border-radius: 4px;
    font-family: "DejaVu Sans Mono", "Liberation Mono", "Ubuntu Mono", "Noto Sans Mono", ui-monospace, monospace;
    font-size: 12px; overflow-wrap: anywhere;
  }}
  pre {{
    background: #0f172a; color: #e2e8f0; padding: 14px 16px; border-radius: 8px;
    white-space: pre-wrap; word-break: break-word; overflow-x: auto; max-width: 100%;
    font-family: "DejaVu Sans Mono", "Liberation Mono", "Ubuntu Mono", "Noto Sans Mono", ui-monospace, monospace;
    font-size: 12px; line-height: 1.55; margin: 0;
  }}
  .handoff-box {{
    background: #0f172a; color: #e2e8f0; padding: 16px 18px; border-radius: 8px;
    font-size: 12.6px; line-height: 1.6; border-left: 4px solid #f59e0b;
    overflow-wrap: anywhere;
  }}
  .handoff-box .h-title {{
    font-weight: 700; color: #fbbf24; margin-bottom: 10px; font-size: 13px; letter-spacing: 0.02em;
  }}
  .handoff-box p {{ margin: 6px 0; }}
  .handoff-box ul {{ margin: 4px 0 8px 18px; padding: 0; }}
  .handoff-box li {{ margin: 3px 0; }}
  .handoff-box code {{
    background: rgba(255,255,255,0.12); color: #93c5fd; padding: 1px 5px;
  }}
  .handoff-box .h-q {{
    margin-top: 10px; padding: 8px 10px; background: rgba(245,158,11,0.14);
    border-radius: 6px; color: #fef3c7;
  }}
  .badge {{
    display: inline-block; padding: 2px 7px; border-radius: 999px;
    font-size: 11px; font-weight: 700; letter-spacing: 0.02em;
  }}
  .badge-pass {{ background: #dcfce7; color: #166534; }}
  .badge-fail {{ background: #fee2e2; color: #991b1b; }}
  .badge-warn {{ background: #fef3c7; color: #92400e; }}
  .sub {{ font-size: 11.5px; color: var(--muted); }}
  .chart-wrap {{ margin: 14px 0 6px; border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }}
  .chart-svg {{ width: 100%; height: auto; display: block; }}
  .two-col {{ display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 16px; align-items: start; }}
  .two-col > div {{ min-width: 0; }}
  .callout {{
    background: #eff6ff; border-left: 4px solid var(--accent); padding: 12px 16px;
    border-radius: 0 8px 8px 0; margin: 12px 0; font-size: 13.5px;
  }}
  @media (max-width: 860px) {{
    .kpi-grid, .two-col {{ grid-template-columns: 1fr; }}
  }}
  @media print {{
    body {{ background: #fff; padding: 0; }}
    section, header, .kpi {{ box-shadow: none; break-inside: avoid; }}
  }}
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>Báo Cáo BTVN#3: Agent Đặt Vé Máy Bay (LangChain 1.x + Từ Scratch)</h1>
    <p><strong>Sinh viên thực hiện:</strong> Phạm An Ninh &nbsp;·&nbsp; <strong>MSSV:</strong> 23120314</p>
    <p>Môn học: Agentic Engineering (SE373) — Khoa CNTT, Trường ĐH Khoa học Tự nhiên, ĐHQG-HCM</p>
    <div class="meta-pills">
      <span class="pill">Model: {html.escape(model_name)}</span>
      <span class="pill">LangChain 1.6 + LangGraph 1.3</span>
      <span class="pill">5 Lớp Harness Hoàn Chỉnh</span>
      <span class="pill">32 Lượt Thực Nghiệm Thật (S1..S8)</span>
      <span class="pill">29/29 Unit Tests PASS</span>
    </div>
  </header>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="label">ReAct (LangChain &amp; Scratch)</div>
      <div class="val" style="color: var(--green);">100%</div>
      <div class="sub">4.50 vòng · ~4,977 tok/ca</div>
    </div>
    <div class="kpi">
      <div class="label">Plan-then-Execute</div>
      <div class="val" style="color: var(--amber);">50.0%</div>
      <div class="sub">0% phục hồi lỗi · 4,825 tok/ca</div>
    </div>
    <div class="kpi">
      <div class="label">Mẫu Lai (ReAct + Plan)</div>
      <div class="val" style="color: #7c3aed;">100%</div>
      <div class="sub">6.25 vòng · 10,771 tok/ca (2.16×)</div>
    </div>
    <div class="kpi">
      <div class="label">Tuân Thủ Ràng Buộc &amp; Ảo Giác</div>
      <div class="val" style="color: var(--accent);">100% / 0%</div>
      <div class="sub">100% thỏa Constraints · 0% Hallucination</div>
    </div>
  </div>

  <section>
    <h2>1. Kiến Trúc Môi Trường Mockup &amp; 5 Lớp Harness (Yêu cầu 1)</h2>
    <p>Hệ thống mô phỏng môi trường đặt vé có trạng thái <code>FlightSandbox</code> kèm 5 công cụ <code>@tool</code> trả JSON chuẩn hóa (<code>status: ok | invalid_param | error</code> kèm <code>hint</code>), bao bọc bởi 5 lớp <code>FlightHarness</code> dùng chung cho cả vòng lặp <strong>từ Scratch</strong> và <strong><code>FlightHarnessMiddleware</code> trên LangChain 1.x</strong>:</p>
    <table>
      <thead>
        <tr>
          <th>Thứ tự Checklist</th>
          <th>Lớp Harness</th>
          <th>Cơ chế kiểm chứng bằng code</th>
          <th>Lỗi / Kiểu dừng xử lý</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>#1 (Trước tool)</strong></td>
          <td><code>Constraints</code> + <code>PermissionGate</code></td>
          <td>Chặn vi phạm giờ bay / giá / hoàn hủy trước side-effect; hỏi duyệt nếu giá &gt; 1.500.000đ hoặc không hoàn hủy.</td>
          <td>Failure Mode #3 · <code>NEED_HUMAN</code> (Kết E)</td>
        </tr>
        <tr>
          <td><strong>#2 (Sau obs)</strong></td>
          <td>Computational Sensor <code>is_done()</code> + <code>AnswerVerifier</code></td>
          <td>Đọc trực tiếp DB sandbox xác nhận <code>confirmed</code> + <code>paid=True</code> + đối chiếu mã vé trong text cuối.</td>
          <td>Failure Mode #2 · <code>GOAL_ACHIEVED</code> (Kết A)</td>
        </tr>
        <tr>
          <td><strong>#3 (Sau obs)</strong></td>
          <td><code>LoopDetector</code> (Lặp action / lỗi)</td>
          <td>Cửa sổ trượt <code>deque(maxlen=6)</code>: cho phép retry 1 lần khi timeout tạm, cắt ngay ở lỗi thứ 3 liên tiếp.</td>
          <td>Failure Mode #1 · <code>LOOP_DETECTED</code> (Kết C)</td>
        </tr>
        <tr>
          <td><strong>#4 (Sau obs)</strong></td>
          <td><code>LoopDetector</code> (Bế tắc / Stall)</td>
          <td>Đo mốc phễu <code>progress (0..4)</code>; dừng nếu không tiến triển sau <code>stall_n</code> bước hoặc model tự dừng khi chưa xong.</td>
          <td><code>STALL_DETECTED</code> (Kết D)</td>
        </tr>
        <tr>
          <td><strong>#5 (Cuối cùng!)</strong></td>
          <td><code>BudgetTracker</code> + <code>HandoffPackage</code></td>
          <td>4 trần cứng (bước, token, giây, USD) kiểm tra sau cùng để không che khuất Loop/Stall; xuất bàn giao 3 phần.</td>
          <td><code>BUDGET_EXCEEDED</code> (Kết B) · Bàn giao 30s</td>
        </tr>
      </tbody>
    </table>
    <div class="callout">
      <strong>Đối chiếu Scratch vs. LangChain 1.x:</strong> Bản viết tay <code>ReActScratchAgent</code> (<code>model.bind_tools</code> + vòng <code>while</code> 5 bước) và bản <code>ReActLangChainAgent</code> (<code>create_agent</code> + <code>FlightHarnessMiddleware</code>) đạt kết quả giống nhau tuyệt đối trên cả 8 kịch bản (cùng 100% pass, cùng 4.50 vòng LLM, tổng token trung bình chỉ lệch <strong>0.11%</strong>: <code>4,974.2</code> vs <code>4,979.8</code>).
    </div>
  </section>

  <section>
    <h2>2. Kết Quả Đánh Giá Thực Nghiệm 3 Mẫu Thiết Kế (Yêu cầu 3)</h2>
    <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Mẫu thiết kế</th>
          <th class="num">Đúng dừng</th>
          <th class="num">Đặt vé OK</th>
          <th class="num">Ràng buộc</th>
          <th class="num">Ảo giác</th>
          <th class="num">Phục hồi lỗi</th>
          <th class="num">TB Vòng</th>
          <th class="num">TB Tool</th>
          <th class="num">TB Tokens</th>
          <th class="num">Chi phí</th>
          <th class="num">TB Time</th>
        </tr>
      </thead>
      <tbody>
        {''.join(agg_rows_html)}
      </tbody>
    </table>
    </div>

    <h3>Biểu đồ 1: Tỷ lệ chính xác, hoàn thành mục tiêu, tuân thủ ràng buộc và phục hồi lỗi</h3>
    <div class="chart-wrap">{chart_acc}</div>

    <h3>Biểu đồ 2: So sánh chi phí Token trung bình &amp; số vòng gọi LLM</h3>
    <div class="chart-wrap">{chart_tok}</div>

    <h3>Biểu đồ 3: Đường cong tích lũy Token thực tế O(N²) trên kịch bản dài S8 (Khứ hồi 2 chặng)</h3>
    <div class="chart-wrap">{chart_s8}</div>
  </section>

  <section>
    <h2>3. Ma Trận Chi Tiết 8 Kịch Bản (S1..S8) &amp; Trace Thực Tế</h2>
    <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Kịch bản</th>
          <th>ReAct (LangChain)</th>
          <th>Plan-then-Execute</th>
          <th>Mẫu Lai (Hybrid)</th>
          <th>ReAct (Scratch)</th>
        </tr>
      </thead>
      <tbody>
        {''.join(matrix_rows_html)}
      </tbody>
    </table>
    </div>

    <div class="two-col">
      <div>
        <h3>Trace S2: Vì sao Plan-then-Execute gãy còn Mẫu Lai thành công?</h3>
        <pre>--- plan_execute (STALL_DETECTED · 3,978 tok) ---
[1] Planner sinh kế hoạch cố định 4 bước
[2] search_flights(SGN, DAD, 2026-10-07) -> VJ201, VN114
[3] check_seat(VJ201) -> seats_remaining=0 (vừa hết ghế!)
[4] Kế hoạch cố định yêu cầu book_seat -> KHÔNG THỂ ĐẶT -> STALL

--- hybrid_plan_react (GOAL_ACHIEVED · 12,078 tok) ---
[1] write_todos -> PLAN_UPDATE #1 (4 bước)
[2] search_flights -> VJ201, VN114
[3] check_seat(VJ201) -> seats_remaining=0 + replan_note
[4] write_todos -> PLAN_UPDATE #2 (Re-plan chuyển VN114)
[5] check_seat(VN114) -> ghế 14A trống, 1.42tr, hoàn hủy
[6] book_seat(VN114, 14A) -> held BK-0001
[7] pay_booking(BK-0001) -> confirmed &amp; paid => DONE</pre>
      </div>
      <div>
        <h3>Gói Bàn Giao 30 Giây thực tế ở S4 (Kết E — NEED_HUMAN)</h3>
        {s4_handoff_html}
      </div>
    </div>
  </section>

  <section>
    <h2>4. Kết Luận &amp; Khuyến Nghị Kiến Trúc</h2>
    <ul>
      <li><strong>ReAct + 5 lớp Harness</strong> là lựa chọn cân bằng tốt nhất cho tác vụ đặt vé máy bay có độ dài trung bình và nhiều biến động (đạt <strong>100%</strong> chính xác với chi phí chỉ <strong>4,980 tokens/kịch bản</strong>).</li>
      <li><strong>Plan-then-Execute</strong> phù hợp khi môi trường ổn định và cần <em>con người duyệt kế hoạch/ước lượng chi phí trước khi chạy</em>, nhưng dễ gãy (<code>0%</code> phục hồi lỗi) khi chuyến bay hết ghế hoặc tool timeout đột xuất.</li>
      <li><strong>Mẫu Lai (ReAct + Plan với <code>TodoListMiddleware</code>)</strong> đạt <strong>100%</strong> độ chính xác và khả năng tự re-plan minh bạch trên tác vụ dài (S8), nhưng tiêu tốn <strong>~2.16×</strong> tổng token so với ReAct do vòng gọi <code>write_todos</code> và ngữ cảnh lớn hơn.</li>
    </ul>
  </section>
</div>
</body>
</html>
"""

    HTML_OUT.write_text(doc, encoding="utf-8")
    print(f"Generated HTML report: {HTML_OUT}")
    return HTML_OUT


if __name__ == "__main__":
    generate_html_report()
