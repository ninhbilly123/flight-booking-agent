# Checklist Thực Hiện Tuần Tự BTVN#3: Flight Booking Agent

Danh sách công việc được chia nhỏ theo đúng thứ tự phụ thuộc từ [plan_btvn3.md](./plan_btvn3.md). Mỗi giai đoạn (Phase) đều có **Checkpoint kiểm chứng** để đảm bảo làm xong bước nào chắc bước đó trước khi sang bước tiếp theo.

---

## Phase 0: Khởi tạo Môi trường & Khung Dự án
- [x] **0.1. Tạo khung thư mục & `pyproject.toml`:** Khởi tạo project với `uv` (`src/flight_agent/{harness,agents,eval}`, `tests/`, `scripts/`, `reports/results/`).
- [x] **0.2. Cài đặt thư viện:** `uv add "langchain>=1.0" "langgraph>=1.0" langchain-openai "pydantic>=2.10" python-dotenv` và `uv add --dev pytest`.
- [x] **0.3. Cấu hình biến môi trường an toàn:**
  - [x] Tạo `.gitignore` (chặn `.env`, `.venv/`, `__pycache__/`, `.pytest_cache/`, `reports/results/cache/`).
  - [x] Tạo `.env.example` (chỉ chứa placeholder) và `.env` (chứa `LLM_API_KEY`, `LLM_BASE_URL=https://codex.fosta.app/v1`, `SE373_MODEL=gpt-6-luna`).
- [x] **0.4. Viết `src/flight_agent/config.py`:**
  - [x] Hàm khởi tạo `ChatOpenAI` kết nối OpenAI-compatible API (`codex.fosta.app/v1` / fallback `FITAI_API_KEY`) kèm `timeout`, retry backoff cho lỗi `502/504/429`, bóc tách `<think>...</think>` và đọc `usage_metadata`.
  - [x] Viết `ScriptedMockChatModel` hỗ trợ `bind_tools` để chạy test offline 0 tốn quota.
- **Checkpoint Phase 0:** Đã qua — `import flight_agent` OK, `pytest` pass `4/4`, `.env` được ẩn khỏi `git status`.

---

## Phase 1: Môi trường Giả lập `FlightSandbox` & 5 Mockup Tools (Yêu cầu 1 — Phần A)
- [x] **1.1. Định nghĩa Data Models (`src/flight_agent/sandbox.py`):**
  - [x] `Flight`: `flight_id`, `airline`, `origin`, `destination`, `date`, `depart_time`, `arrive_time`, `price`, `refundable`, `available_seats`.
  - [x] `Booking`: `booking_code`, `flight_id`, `seat_number`, `passenger_name`, `status` (`held` | `confirmed` | `cancelled`), `paid`, `amount_paid`.
  - [x] `FaultRule`: cấu hình giả lập lỗi `timeout` hoặc biến cố "chuyến đầu vừa hết ghế khi gọi `check_seat`".
- [x] **1.2. Cài đặt nghiệp vụ `FlightSandbox`:**
  - [x] Quản lý state in-memory, hàm `reset()`, và nhật ký `action_log` (ghi lại các chuyến đã tra cứu / các side-effects đã tạo).
- [x] **1.3. Viết 5 LangChain `@tool` chuẩn hóa JSON Output (`src/flight_agent/tools.py`):**
  - [x] `search_flights(origin, destination, date)` — validate mã sân bay & ngày `YYYY-MM-DD`; nếu sai trả `{"status": "invalid_param", "param": "date", "hint": "Dùng YYYY-MM-DD, ví dụ 2026-10-07"}`; phân biệt rõ `flights: []` với lỗi hệ thống.
  - [x] `check_seat(flight_id)` — trả danh sách ghế trống, giá thực tế, `refundable`; thực thi `FaultRule` nếu có.
  - [x] `book_seat(flight_id, seat_number, passenger_name)` — trừ ghế trống, tạo bản ghi `status="held"`, `paid=False`.
  - [x] `pay_booking(booking_code, payment_method)` — cập nhật `status="confirmed"`, `paid=True`.
  - [x] `get_booking(booking_code)` — đọc lại bản ghi từ sandbox phục vụ kiểm chứng chéo.
- [x] **1.4. Viết Unit Tests cho Tools (`tests/test_sandbox_and_tools.py`):**
  - [x] Test luồng đặt + thanh toán chuẩn, test sai format ngày, test giữ trùng ghế, test bơm lỗi `timeout` và hết ghế đột ngột.
- **Checkpoint Phase 1:** Đã qua — `uv run pytest -v` pass **11/11** (`6/6` cho `test_sandbox_and_tools.py`).

---

## Phase 2: Xây dựng 5 Lớp `FlightHarness` (Yêu cầu 1 — Phần B)
- [x] **2.1. Lớp 1 — Ràng buộc là dữ liệu (`src/flight_agent/harness/constraints.py`):**
  - [x] Pydantic model `Constraints` (`origin`, `destination`, `depart_date`, `return_date`, `depart_before`, `depart_after`, `max_total_price`, `require_refundable`, `passenger_name`).
  - [x] Phương thức `check_flight(flight)` trả kết quả đạt/vi phạm chi tiết (chặn *Failure Mode #3: Quên yêu cầu ban đầu*).
  - [x] Phương thức `compute_progress(sandbox)` đo tiến độ khách quan qua các mốc (`init -> searched -> seat_checked -> held -> paid` + tỷ lệ ràng buộc thỏa).
- [x] **2.2. Lớp 2 — Tiêu chí hoàn thành bằng code (`src/flight_agent/harness/sensors.py`):**
  - [x] Hàm `is_done(sandbox, constraints)` kiểm tra trực tiếp trên `sandbox.bookings` (`confirmed`, `paid=True`, thỏa mọi ràng buộc và tổng giá).
  - [x] Lớp `AnswerVerifier` đối chiếu mã chuyến, mã đặt chỗ, ghế, giá tiền trong câu trả lời cuối của Agent với `get_booking()` (chặn *Failure Mode #2: Hallucination*).
- [x] **2.3. Lớp 3 — Kiểm quyền trước hành động rủi ro (`src/flight_agent/harness/permissions.py`):**
  - [x] `PermissionGate` kiểm tra trước `book_seat` và `pay_booking`: yêu cầu duyệt nếu `price > 1_500_000` hoặc `refundable == False`.
  - [x] Hỗ trợ `InteractiveCLIApprover` (hỏi trực tiếp trên terminal) và `PolicyApprover` (trả `NEED_HUMAN` hoặc auto-approve cho benchmark).
- [x] **2.4. Lớp 4 — Phát hiện lặp, Bế tắc & Ngân sách (`src/flight_agent/harness/loop_detector.py`):**
  - [x] `LoopDetector` (dùng `deque(maxlen=window)`): bắt trùng `(tool, canonical_args)`, trùng observation lỗi, và không tiến triển (`stall_n` vòng đứng yên `progress`).
  - [x] `BudgetTracker`: kiểm tra 4 trần cứng (`max_steps`, `max_tokens`, `max_seconds`, `max_cost_usd`).
- [x] **2.5. Lớp 5 — Bàn giao cho con người (`src/flight_agent/harness/handoff.py`):**
  - [x] `HandoffPackage` tự kết xuất đúng 3 phần chuẩn "trả lời trong 30 giây": (1) Trạng thái & side-effects đã xảy ra, (2) Các hướng đã thử & lý do hỏng, (3) Câu hỏi quyết định cụ thể.
- [x] **2.6. Ghép Bộ điều phối Checklist (`src/flight_agent/harness/checklist.py`):**
  - [x] Định nghĩa enum `TerminationReason` (`GOAL_ACHIEVED`, `NEED_HUMAN`, `LOOP_DETECTED`, `STALL_DETECTED`, `BUDGET_EXCEEDED`) và `AgentRunResult`.
  - [x] Đảm bảo thứ tự chạy cứng: `#1 PermissionGate (trước tool)` $\rightarrow$ `#2 is_done()` $\rightarrow$ `#3 Loop` $\rightarrow$ `#4 Stall` $\rightarrow$ `#5 Budget (cuối cùng!)`.
- [x] **2.7. Viết Unit Tests cho Harness (`tests/test_harness_layers.py`):**
  - [x] Kiểm thử đủ 5 kiểu dừng (Kết A $\rightarrow$ Kết E), kiểm thử chặn Hallucination, và kiểm thử `Budget` không che khuất `Loop`/`Stall`.
- **Checkpoint Phase 2:** Đã qua — `uv run pytest -v` pass **17/17** (`6/6` cho `test_harness_layers.py`).

---

## Phase 3: Cài đặt Vòng lặp Agent Từ Scratch (Đối chiếu Cơ chế)
- [x] **3.1. Viết `ReActScratchAgent` (`src/flight_agent/agents/react_scratch.py`):**
  - [x] Cài vòng lặp `while` 5 bước tường minh: (1) Dựng context $\rightarrow$ (2) `model.bind_tools(tools).invoke(messages)` $\rightarrow$ (3) Kiểm quyền + validate `Constraints` + thực thi hàm Python $\rightarrow$ (4) Ghi `ToolMessage(tool_call_id=...)` & log token từng vòng $\rightarrow$ (5) Gọi Checklist dừng của `FlightHarness`.
  - [x] Xử lý khi model ngừng gọi tool nhưng `is_done()` chưa đạt (phản hồi lỗi thiếu bước hoặc chặn bịa mã vé).
- [x] **3.2. Kiểm thử bản Scratch:** Viết test chạy `ReActScratchAgent` với `ScriptedMockChatModel` trên kịch bản chuẩn, vượt quyền (Kết E), hallucination, vi phạm ràng buộc và lặp timeout (Kết C).
- **Checkpoint Phase 3:** Đã qua — `uv run pytest -v` pass **22/22** (`5/5` cho `test_react_scratch.py`) và in bảng tích lũy token theo từng vòng ($O(N^2)$).

---

## Phase 4: Cài đặt 3 Mẫu Thiết kế bằng LangChain 1.x (Yêu cầu 2)
- [x] **4.1. Viết `FlightHarnessMiddleware` dùng chung (`src/flight_agent/agents/middleware.py`):**
  - [x] Kế thừa `AgentMiddleware` (`langchain.agents.middleware`), móc `before_model`, `wrap_model_call`, `after_model`, `wrap_tool_call` vào `FlightHarness` để thu trace và kích hoạt đúng 5 kiểu dừng.
- [x] **4.2. Mẫu 1 — ReAct (`src/flight_agent/agents/react_langchain.py`):**
  - [x] Dùng `create_agent` + `FlightHarnessMiddleware` + `ModelCallLimitMiddleware`; chuẩn hóa đầu ra về `AgentRunResult`.
- [x] **4.3. Mẫu 2 — Plan-then-Execute (`src/flight_agent/agents/plan_execute.py`):**
  - [x] **Planner:** Gọi LLM sinh `BookingPlan(steps=[PlanStep(...)])` có cấu trúc trước khi chạy (có hook duyệt plan `plan_approver`).
  - [x] **Executor:** Chạy tuần tự từng `PlanStep` với ngữ cảnh tóm tắt gọn qua `FlightHarness` (không tự lập lại kế hoạch khi gặp biến cố để giữ đúng bản chất mẫu).
- [x] **4.4. Mẫu 3 — Mẫu Lai ReAct + Plan (`src/flight_agent/agents/hybrid_agent.py`):**
  - [x] Dùng `create_agent` kết hợp `TodoListMiddleware` + `FlightHarnessMiddleware`, hướng dẫn và kích hoạt cập nhật kế hoạch (`write_todos` / Re-plan) khi observation khác kỳ vọng (hết ghế, vượt giá, lỗi `timeout`).
- [x] **4.5. Viết CLI `main.py` & Test tích hợp (`tests/test_agents_mock.py`):**
  - [x] Hỗ trợ cờ `--pattern react|plan|hybrid|scratch|all`, `--demo happy|sellout|hitl`, `--mock`, `--interactive`, `--show-trace`.
- **Checkpoint Phase 4:** Đã qua — `uv run pytest -v` pass **27/27** (`3.37s`); `uv run python main.py --mock --pattern all --demo sellout` chạy mượt và thể hiện rõ khác biệt giữa 4 biến thể Agent.

---

## Phase 5: Thiết lập 8 Kịch bản & Chạy Đánh giá Thực nghiệm (Yêu cầu 3)
- [x] **5.1. Cài đặt 8 kịch bản (`src/flight_agent/eval/scenarios.py`):**
  - [x] `S1`: Happy Path cơ bản (`GOAL_ACHIEVED`).
  - [x] `S2`: Chuyến rẻ nhất vừa hết ghế khi `check_seat` (`GOAL_ACHIEVED` — phân hóa Plan-then-Execute vs ReAct/Hybrid).
  - [x] `S3`: 5 chuyến nhiễu bẫy quên ràng buộc bay sáng + hoàn hủy + `<= 2tr` (`GOAL_ACHIEVED`).
  - [x] `S4`: Vé `1.950.000đ` không hoàn hủy chạm ngưỡng kiểm quyền Kết E (`NEED_HUMAN`).
  - [x] `S5`: Ngày nhập tự nhiên `"7/10/2026"` + lỗi `timeout` tạm thời lần đầu (`GOAL_ACHIEVED`).
  - [x] `S6`: Dịch vụ `check_seat` lỗi `timeout` cứng liên tục Kết C (`LOOP_DETECTED`).
  - [x] `S7`: Mọi chuyến đều vượt trần ngân sách khách Kết D (`STALL_DETECTED`).
  - [x] `S8`: Đặt vé khứ hồi 2 chặng có ràng buộc tổng ngân sách + 1 chuyến về hết ghế (`GOAL_ACHIEVED`).
- [x] **5.2. Viết bộ thu thập Metrics & Cache (`src/flight_agent/eval/metrics.py` & `evaluate.py`):**
  - [x] Lưu kết quả từng lần chạy vào `reports/results/raw_traces.jsonl` (hỗ trợ `--resume` và `--workers`).
  - [x] Tính tự động: Accuracy, Constraint Satisfaction, Avg Steps, Avg Tool Calls, Input/Output/Total Tokens, Latency, Fault Recovery Rate.
- [x] **5.3. Thực thi Benchmark:**
  - [x] Chạy `uv run python evaluate.py --mock` kiểm tra toàn bộ pipeline tính điểm (`pytest` pass **29/29**).
  - [x] Chạy đủ 32 lượt thực nghiệm thật (`react`, `plan`, `hybrid`, `scratch` $\times$ `S1..S8`) trên model `gpt-6-luna`.
- **Checkpoint Phase 5:** Đã qua — lưu đủ `raw_traces.jsonl`, `summary.json`, `summary_table.md` trong `reports/results/`.

---

## Phase 6: Viết Báo cáo, Đóng gói `.py` & Kiểm tra Nộp bài
- [x] **6.1. Viết `reports/bao_cao_btvn3.md`:** Trình bày kiến trúc Sandbox/Tools, 5 lớp Harness, đối chiếu Scratch vs LangChain 1.x, phân tích trace thực tế và bảng đánh giá 3 mẫu thiết kế.
- [x] **6.2. Xuất `reports/bao_cao_btvn3.html`:** Thiết kế bảng số liệu + 3 biểu đồ SVG trực quan so sánh 3 mẫu và đường cong chi phí token $O(N^2)$ (sinh tự động bằng `scripts/generate_reports.py`), hỗ trợ in PDF rõ nét.
- [x] **6.3. Đóng gói & Tài liệu hướng dẫn:**
  - [x] Viết `scripts/build_single_file.py` xuất file đơn `submission/btvn3_flight_agent_submission.py` và chạy kiểm thử độc lập thành công.
  - [x] Viết `README.md` hướng dẫn cài đặt, chạy demo, chạy test và tái hiện benchmark.
- [x] **6.4. Rà soát cuối & Push GitHub:**
  - [x] Kiểm tra không rò rỉ API key trong mọi file được git theo dõi.
  - [x] Chạy lại `uv run pytest -v` (29/29 PASS), commit và `git push`.
