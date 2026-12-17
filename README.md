# Flight Booking Agent — BTVN#3 (LangChain 1.x + Implement Từ Scratch)

**Sinh viên thực hiện:** Phạm An Ninh — **MSSV:** `23120314`  
Dự án **BTVN#3** môn *Agentic Engineering (SE373)* — Khoa CNTT, Trường ĐH Khoa học Tự nhiên, ĐHQG-HCM: xây dựng **Agent đặt vé máy bay** đầy đủ 5 lớp Harness, cài đặt cả 3 mẫu thiết kế (`ReAct`, `Plan-then-Execute`, `Mẫu Lai`) trên **LangChain 1.6** kết hợp vòng lặp **từ Scratch** đối chiếu, và đánh giá thực nghiệm trên 8 kịch bản (`S1..S8`).

---

## 1. Cấu Trúc Dự Án

```text
flight-booking-agent/
├── main.py                                   # CLI chạy demo từng mẫu Agent (hỗ trợ --mock & --interactive HITL)
├── evaluate.py                               # Chạy benchmark 8 kịch bản S1..S8 (hỗ trợ --resume, --workers, --mock)
├── src/flight_agent/
│   ├── config.py                             # Khởi tạo OpenAI-compatible ChatModel, retry backoff & ScriptedMockChatModel
│   ├── sandbox.py                            # Môi trường đặt vé có trạng thái (FlightSandbox) + Fault Injection
│   ├── tools.py                              # 5 LangChain @tool chuẩn hóa Structured JSON Output
│   ├── harness/                              # 5 lớp Harness dùng chung cho Scratch & LangChain 1.x
│   │   ├── constraints.py                    # Lớp 1: Ràng buộc là dữ liệu (Constraints) + compute_progress()
│   │   ├── sensors.py                        # Lớp 2: Computational Sensor is_done() + AnswerVerifier chống Hallucination
│   │   ├── permissions.py                    # Lớp 3: PermissionGate kiểm quyền trước tool (HITL interactive & policy)
│   │   ├── loop_detector.py                  # Lớp 4: LoopDetector (trùng action/lỗi/stall) + BudgetTracker 4 trần cứng
│   │   ├── handoff.py                        # Lớp 5: Gói bàn giao 30 giây HandoffPackage (3 mục chuẩn)
│   │   └── checklist.py                      # Bộ điều phối Checklist 5 bước đúng thứ tự ưu tiên
│   ├── agents/
│   │   ├── react_scratch.py                  # Đối chiếu: Vòng lặp ReAct 5 bước viết tay từ scratch
│   │   ├── middleware.py                     # FlightHarnessMiddleware(AgentMiddleware) cho LangChain 1.x
│   │   ├── react_langchain.py                # Mẫu 1: ReAct bằng create_agent + FlightHarnessMiddleware
│   │   ├── plan_execute.py                   # Mẫu 2: Plan-then-Execute (Structured Planner -> Sequential Executor)
│   │   └── hybrid_agent.py                   # Mẫu 3: Mẫu Lai (create_agent + TodoListMiddleware + Re-plan)
│   └── eval/
│       ├── scenarios.py                      # 8 kịch bản chuẩn hóa S1..S8 (5 kiểu dừng & 4 Failure Modes)
│       └── metrics.py                        # Tổng hợp metrics, lưu cache JSONL & xuất bảng Markdown
├── tests/                                    # 29 unit & integration tests (pytest)
├── scripts/
│   ├── generate_reports.py                   # Tự sinh báo cáo HTML kèm 3 biểu đồ SVG từ summary.json
│   └── build_single_file.py                  # Đóng gói toàn bộ core thành 1 file .py độc lập nộp LMS
├── submission/
│   └── btvn3_flight_agent_submission.py      # File .py độc lập chạy được ngay
└── reports/
    ├── bao_cao_btvn3.md                      # Báo cáo kỹ thuật & đánh giá chi tiết (Markdown)
    ├── bao_cao_btvn3.html                    # Báo cáo trực quan kèm 3 biểu đồ SVG (sẵn sàng in PDF)
    └── results/                              # Trace log thật (raw_traces.jsonl, summary.json, summary_table.md)
```

---

## 2. Cài Đặt & Cấu Hình

```bash
# 1. Cài dependencies bằng uv
uv sync

# 2. Tạo file .env từ mẫu và điền API key (KHÔNG commit .env lên git)
cp .env.example .env
```

Nội dung `.env` mẫu hỗ trợ mọi endpoint chuẩn OpenAI-compatible (`codex.fosta.app`, FIT-AI, OpenAI):
```env
LLM_API_KEY=your_api_key_here
LLM_BASE_URL=https://codex.fosta.app/v1
SE373_MODEL=gpt-6-luna
```

---

## 3. Cách Chạy

### 3.1. Chạy Kiểm Thử Tự Động (Offline, 0 tốn token)
```bash
uv run pytest -v
```

### 3.2. Chạy Demo CLI (`main.py`)
```bash
# Demo offline cả 4 biến thể trên kịch bản chuyến đầu bất ngờ hết ghế (S2)
uv run python main.py --mock --pattern all --demo sellout --show-trace

# Chạy mẫu ReAct bằng model thật trong .env
uv run python main.py --pattern react --demo happy --show-trace

# Chạy tương tác Human-in-the-Loop (hỏi y/N trực tiếp trên terminal khi gặp Kết E)
uv run python main.py --pattern react --demo hitl --interactive
```

### 3.3. Chạy Đánh Giá Thực Nghiệm Yêu Cầu 3 (`evaluate.py`)
```bash
# Kiểm thử pipeline offline (--mock)
uv run python evaluate.py --mock

# Chạy benchmark thật trên model cấu hình trong .env (có cache --resume & chạy song song 3 luồng)
uv run python evaluate.py --patterns react,plan,hybrid,scratch --workers 3 --resume
```

### 3.4. Sinh Lại Báo Cáo HTML & File Đơn `.py` Nộp LMS
```bash
# Sinh lại reports/bao_cao_btvn3.html từ reports/results/summary.json
uv run python scripts/generate_reports.py

# Đóng gói file đơn submission/btvn3_flight_agent_submission.py và chạy thử
uv run python scripts/build_single_file.py
uv run python submission/btvn3_flight_agent_submission.py --mock --pattern all --demo sellout
```

---

## 4. Tóm Tắt Kết Quả Thực Nghiệm (`gpt-6-luna`, 32 lượt trên `S1..S8`)

| Mẫu thiết kế | Đúng kiểu dừng | Hoàn thành đặt vé | Tuân thủ ràng buộc | Phục hồi lỗi | TB vòng LLM | TB Total Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `react_langchain` | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **4.50** | **4,979.8** |
| `react_scratch` *(đối chiếu)* | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **4.50** | **4,974.2** |
| `plan_execute` | **50.0%** | **40.0%** | **100.0%** | **0.0%** | 4.50 | **4,824.8** |
| `hybrid_plan_react` | **100.0%** | **100.0%** | **100.0%** | **100.0%** | 6.25 | **10,771.4** |

Chi tiết phân tích trace log và biểu đồ $O(N^2)$ xem tại [reports/bao_cao_btvn3.md](./reports/bao_cao_btvn3.md) và [reports/bao_cao_btvn3.html](./reports/bao_cao_btvn3.html).
