# Kế Hoạch Triển Khai BTVN#3: Agent Đặt Vé Máy Bay (LangChain 1.x + Từ Scratch)

Kế hoạch này bám sát toàn bộ lý thuyết Chương 03 trong [tom_tat_agent_AI.md](./tom_tat_agent_AI.md) (Môn *Agentic Engineering* — Khoa CNTT, ĐH KHTN ĐHQG-HCM).

> **Lưu ý hạ tầng FIT-AI (`https://api-fit.hcmus.edu.vn/v1`, model `Qwen-27B`):**
> Qua kiểm tra thực tế, máy chủ FIT-AI đôi lúc trả về `502 Bad Gateway` / `504 Gateway Time-out` hoặc giới hạn `429` khi quá tải GPU. Vì vậy kiến trúc dưới đây thiết kế sẵn:
> 1. **Cơ chế Retry + Timeout + Lưu cache trace từng kịch bản** (chạy nối tiếp, không bắn request song song, tự resume nếu đứt quãng).
> 2. **Chế độ `--mock` (Deterministic Scripted LLM)** để chạy toàn bộ unit test và kiểm thử logic 5 lớp Harness tức thì mà không tốn quota.
> 3. **Cấu hình linh hoạt qua `.env`** (`FITAI_API_KEY`, `FITAI_BASE_URL`, `SE373_MODEL=Qwen-27B`, hỗ trợ chuyển dự phòng sang provider khác nếu server trường bảo trì sát giờ nộp). *Tuyệt đối không hardcode API key trong mã nguồn.*

---

## 1. Cấu Trúc Thư Mục Dự Án (`uv` + Script Đóng Gói Nộp LMS)

Dự án đặt trực tiếp tại `/home/ninh/Learning/AgentAI/flight-booking-agent`, dùng `uv` và có thêm script xuất file `.py` độc lập nếu LMS chỉ cho upload 1 file `.py`:

```text
/home/ninh/Learning/AgentAI/flight-booking-agent/
├── tom_tat_agent_AI.md             # Tài liệu tóm tắt bài giảng Chương 03
├── plan_btvn3.md                   # Bản kế hoạch triển khai chi tiết
├── pyproject.toml                  # Quản lý bằng uv (langchain>=1.0, langgraph>=1.0, langchain-openai, pydantic>=2.10, pytest)
├── .env.example                    # Mẫu cấu hình FITAI_API_KEY, FITAI_BASE_URL, SE373_MODEL (không chứa key thật)
├── .env                            # Chứa FITAI_API_KEY thật (được chặn trong .gitignore)
├── .gitignore
├── main.py                         # CLI chạy demo từng mẫu Agent (hỗ trợ interactive HITL, --pattern, --engine, --mock)
├── evaluate.py                     # Chạy benchmark Yêu cầu 3 trên toàn bộ bộ kịch bản, xuất JSON/CSV + bảng tổng hợp
├── scripts/
│   └── build_single_file.py        # Gộp core modules thành 1 file nộp bài `btvn3_flight_agent_submission.py` (nếu LMS yêu cầu 1 file)
├── src/
│   └── flight_agent/
│       ├── __init__.py
│       ├── config.py               # Khởi tạo ChatModel (FIT-AI Qwen-27B / MockLLM), xử lý strip <think> tag & token usage
│       ├── sandbox.py              # Môi trường đặt vé giả lập có trạng thái (DB chuyến bay, ghế, booking) + Fault Injection
│       ├── tools.py                # Bộ @tool LangChain chuẩn hóa JSON output (status: ok | invalid_param | error + hint)
│       ├── harness/
│       │   ├── __init__.py
│       │   ├── constraints.py      # Lớp 1: Ràng buộc dạng dữ liệu (Constraints) + hàm đo tiến triển (progress)
│       │   ├── sensors.py          # Lớp 2: Tiêu chí hoàn thành bằng code is_done() + AnswerVerifier chống Hallucination
│       │   ├── permissions.py      # Lớp 3: Kiểm quyền trước tool (PermissionGate - HITL interactive & policy mode)
│       │   ├── loop_detector.py    # Lớp 4: LoopDetector (trùng action, trùng lỗi, stall) + BudgetTracker (4 trần cứng)
│       │   ├── handoff.py          # Lớp 5: Gói bàn giao HandoffPackage chuẩn "30 giây" (3 thành phần)
│       │   └── checklist.py        # Bộ điều phối 5 bước Checklist Harness dùng chung cho cả Scratch & LangChain
│       ├── agents/
│       │   ├── __init__.py
│       │   ├── react_scratch.py    # Vòng lặp ReAct + Harness viết thuần từ scratch (5 bước tách bạch Model vs Harness)
│       │   ├── react_langchain.py  # Mẫu 1: ReAct bằng LangChain 1.x create_agent + FlightHarnessMiddleware
│       │   ├── plan_execute.py     # Mẫu 2: Plan-then-Execute (Structured Planner -> Sequential Executor + Harness)
│       │   └── hybrid_agent.py     # Mẫu 3: Mẫu Lai (ReAct + Plan dùng TodoListMiddleware / Adaptive Re-planning)
│       └── eval/
│           ├── __init__.py
│           ├── scenarios.py        # 8 kịch bản kiểm thử chuẩn hóa (bao phủ 5 kiểu dừng & 4 Failure Modes)
│           └── metrics.py          # Thu thập metrics, đường cong token O(N^2), xuất dữ liệu cho báo cáo
├── tests/
│   ├── test_sandbox_and_tools.py   # Kiểm thử mockup tools & chuẩn hóa lỗi JSON
│   ├── test_harness_layers.py      # Kiểm thử 5 lớp Harness & đúng thứ tự ưu tiên 5 điều kiện dừng
│   └── test_agents_mock.py         # Kiểm thử end-to-end 3 mẫu thiết kế + bản Scratch với MockLLM
└── reports/
    ├── bao_cao_btvn3.md            # Báo cáo phân tích chi tiết (kiến trúc, trace log, đánh giá thực nghiệm)
    ├── bao_cao_btvn3.html          # Báo cáo HTML trực quan (bảng biểu, biểu đồ so sánh 3 mẫu, sẵn sàng in PDF)
    └── results/                    # Lưu raw trace JSONL và bảng tổng hợp thực nghiệm từ Qwen-27B
```

---

## 2. Thiết Kế Chi Tiết Yêu Cầu 1: Tool Mockup & 5 Lớp Harness

### 2.1. Môi trường Mockup có trạng thái (`FlightSandbox` & `TOOLS`)

Thay vì trả về chuỗi cố định, `FlightSandbox` quản lý trạng thái chuyến bay, sơ đồ ghế và bảng `bookings` trong bộ nhớ (reset sạch trước mỗi test case), đồng thời hỗ trợ **Fault Injection** (giả lập hết ghế đột ngột ở chuyến đầu, hoặc lỗi `timeout` dịch vụ).

| Tool | Chức năng | Phân loại rủi ro | Chuẩn hóa Output JSON (theo Phần 01.5 & 04.2) |
| :--- | :--- | :--- | :--- |
| `search_flights(origin, destination, date)` | Tra cứu chuyến bay theo mã sân bay (`SGN`, `DAD`, `HAN`) và ngày `YYYY-MM-DD` | Đọc (`READ`) | Phân biệt rõ `{"status": "ok", "flights": [...]}` vs `{"status": "ok", "flights": []}` (hết chuyến thật) vs `{"status": "invalid_param", "param": "date", "hint": "Dùng YYYY-MM-DD, ví dụ 2026-10-07"}` |
| `check_seat(flight_id)` | Xem danh sách ghế trống thực tế (`12A`, `14C`...), giá cuối cùng, điều kiện hoàn hủy (`refundable`) | Đọc (`READ`) | Trả JSON chi tiết ghế & điều kiện vé; hỗ trợ bơm lỗi `{"status": "error", "error": "timeout", "hint": "Dịch vụ kiểm ghế tạm nghẽn, hãy thử chuyến khác hoặc thử lại"}` |
| `book_seat(flight_id, seat_number, passenger_name)` | Giữ ghế tạm thời, sinh mã `booking_code` (VD: `BK-4XJ2`), `status="held"`, `paid=False` | Ghi / Tác dụng phụ (`WRITE`) | Kiểm tra ghế còn trống thật không; chặn giữ chỗ nếu thông tin chuyến vi phạm cứng hoặc ghế không tồn tại |
| `pay_booking(booking_code, payment_method)` | Thanh toán booking đang giữ, chuyển `status="confirmed"`, `paid=True` | Rủi ro tài chính cao (`HIGH_RISK`) | Ghi nhận giao dịch vào DB sandbox; là điểm kiểm quyền quan trọng nhất |
| `get_booking(booking_code)` | Đọc lại bản ghi đặt vé từ DB sandbox | Đọc (`READ`) | Phục vụ kiểm chứng chéo (Cross-verification) cả cho Agent lẫn Sensor `is_done()` |

### 2.2. Năm lớp của Harness & Thứ tự Checklist vòng lặp

Sơ đồ luồng kiểm soát của **Harness** quanh mỗi vòng gọi Model (áp dụng đồng nhất cho cả bản **Từ Scratch** và **`FlightHarnessMiddleware` trên LangChain 1.x**):

```mermaid
flowchart TD
    Start["Bắt đầu vòng lặp k"] --> Ctx["1. Harness dựng Context (Prompt + History + Constraints)"]
    Ctx --> LLM["2. Model sinh suy luận & đề xuất tool_calls"]
    LLM --> HasTool{"Model có gọi tool?"}

    HasTool -- "Không (Model tự dừng)" --> VerifyDone["Sensor Computational: is_done() + AnswerVerifier"]
    VerifyDone -- "Đạt 100% & Không bịa số liệu" --> ExitGoal["Dừng: GOAL_ACHIEVED (Bình thường)"]
    VerifyDone -- "Chưa đặt/chưa trả tiền hoặc bịa ID" --> RejectFake["Chặn Hallucination: Nhắc lại thiếu sót hoặc đánh dấu STALL"]

    HasTool -- "Có gọi tool" --> Perm["Checklist #1 (Trước tool): PermissionGate kiểm quyền"]
    Perm -- "Vượt hạn mức > 1.5tr hoặc vé không hoàn hủy" --> Handoff1["Xuất HandoffPackage -> Dừng: NEED_HUMAN (Bình thường)"]
    Perm -- "Hợp lệ / Được duyệt" --> ExecTool["3 & 4. Harness validate args, gọi Tool, ghi JSON Observation"]

    ExecTool --> CheckDone["Checklist #2 (Sau obs): is_done() đã thỏa mãn?"]
    CheckDone -- "Đã confirmed + paid + khớp Constraints" --> ExitGoal

    CheckDone -- "Chưa xong" --> CheckLoop["Checklist #3: LoopDetector kiểm tra trùng (tool, args) / lỗi lặp"]
    CheckLoop -- "Trùng >= repeat_k" --> Handoff2["Xuất HandoffPackage -> Dừng: LOOP_DETECTED (Bất thường)"]

    CheckLoop -- "Không lặp" --> CheckStall["Checklist #4: Đo đại lượng tiến triển (progress)"]
    CheckStall -- "Đứng yên >= stall_n vòng" --> Handoff3["Xuất HandoffPackage -> Dừng: STALL_DETECTED (Bất thường)"]

    CheckStall -- "Có tiến triển" --> CheckBudget["Checklist #5 (Cuối cùng!): Kiểm tra 4 trần Ngân sách"]
    RejectFake --> CheckBudget
    CheckBudget -- "Vượt bước / token / giây / chi phí" --> Handoff4["Xuất HandoffPackage -> Dừng: BUDGET_EXCEEDED (Bất thường)"]
    CheckBudget -- "Còn ngân sách" --> Start
```

Chi tiết 5 lớp cài đặt trong `src/flight_agent/harness/`:

1. **Ràng buộc là dữ liệu (`Constraints` — `constraints.py`):**
   - Pydantic model lưu cố định yêu cầu gốc của khách: `origin`, `destination`, `depart_date`, `return_date` (nếu khứ hồi), `depart_before`, `depart_after`, `max_total_price`, `require_refundable`, `passenger_name`.
   - Hàm `check_flight(flight)` kiểm tra từng tiêu chí độc lập để chặn **Failure Mode #3 (Quên yêu cầu ban đầu)** ngay trước khi `book_seat` / `pay_booking`.
   - Hàm `compute_progress(sandbox)` tính điểm tiến triển khách quan (tổ hợp giai đoạn phễu `0: init -> 1: searched -> 2: valid_seat_found -> 3: held -> 4: confirmed_and_paid` cùng tỷ lệ ràng buộc đã thỏa) cấp cho `LoopDetector`.
2. **Tiêu chí hoàn thành kiểm bằng code (`Computational Sensor` — `sensors.py`):**
   - Hàm `is_done(sandbox, constraints)` đối chiếu trực tiếp dữ liệu trong `sandbox.bookings` (trạng thái `"confirmed"`, `paid == True`, giá thực trả `<= max_total_price`, đúng ngày/giờ/tuyến/điều kiện hoàn vé).
   - Lớp `AnswerVerifier` kiểm chứng chéo câu trả lời cuối của Agent: trích mã chuyến (`VN...`, `QH...`, `VJ...`), mã vé (`BK-...`) và giá tiền trong văn bản trả lời để đối chiếu với `get_booking(code)` — chặn đứng **Failure Mode #2 (Hallucination)**.
3. **Kiểm quyền (`PermissionGate` — `permissions.py`):**
   - Chặn trước khi chạy `book_seat` / `pay_booking` nếu:
     - Giá vé vượt hạn mức tự quyết `auto_approve_max_price` (mặc định `1_500_000 VND`), **hoặc**
     - Vé không hoàn hủy (`refundable == False`) mà chưa có cờ cho phép trước.
   - Hỗ trợ 2 handler: `InteractiveCLIApprover` (hỏi người dùng trên terminal) và `PolicyApprover` (dùng trong benchmark: dừng chuẩn kiểu `NEED_HUMAN` như **Kết E** bài giảng, hoặc tự duyệt theo kịch bản test).
4. **Phát hiện lặp, Bế tắc & Ngân sách (`LoopDetector` + `BudgetTracker` — `loop_detector.py`):**
   - Kế thừa và mở rộng `LoopDetector` từ Phần 03.4: bắt cả **trùng `(tool, sorted_args)`**, **trùng observation lỗi**, và **bế tắc (`stall_n` vòng không tăng `progress`)**.
   - `BudgetTracker` theo dõi đủ 4 giới hạn cứng (`max_steps`, `max_tokens`, `max_seconds`, `max_cost_usd`) và luôn kiểm tra **cuối cùng** trong checklist để không làm mất nguyên nhân chẩn đoán lặp/bế tắc.
5. **Bàn giao cho con người (`HandoffPackage` — `handoff.py`):**
   - Kết xuất báo cáo bàn giao có cấu trúc đọc hiểu trong <30 giây gồm đúng 3 mục:
     1. `current_state_and_side_effects`: Các booking đã giữ chỗ (`held`) hay chưa tạo gì, trạng thái thanh toán (`paid=False`).
     2. `attempts_and_failures`: Danh sách chuyến đã kiểm tra và lý do bị loại/lỗi.
     3. `actionable_question`: Câu hỏi quyết định cụ thể (VD: *"Duyệt thanh toán chuyến VN122 (08:10, ghế 12A, 1.950.000đ, vé không hoàn hủy) hay hủy giữ chỗ BK-4XJ2?"*).

---

## 3. Thiết Kế Chi Tiết Yêu Cầu 2: Đối Chiếu Scratch vs LangChain & 3 Mẫu Thiết Kế

```mermaid
flowchart LR
    subgraph Core["Tầng Dùng Chung (Sandbox + 5 Lớp Harness)"]
        SB["FlightSandbox & @tool JSON"]
        HN["FlightHarness Checklist (Constraints, Sensor, Permission, LoopDetector, Handoff)"]
    end

    subgraph Scratch["Implement Từ Scratch"]
        RS["0. ReActScratchAgent (Vòng while 5 bước + ChatModel.bind_tools)"]
    end

    subgraph LC["3 Mẫu Thiết Kế trên LangChain 1.x"]
        M1["1. ReActLangChainAgent (create_agent + FlightHarnessMiddleware + ModelCallLimitMiddleware)"]
        M2["2. PlanThenExecuteAgent (Structured Planner -> Sequential Step Executor + Harness)"]
        M3["3. HybridPlanReActAgent (create_agent + TodoListMiddleware + Re-plan khi Observation biến động)"]
    end

    RS --> Core
    M1 --> Core
    M2 --> Core
    M3 --> Core
```

### Đối chiếu 4 bộ Agent sẽ cài đặt:

1. **Bản đối chiếu Từ Scratch (`ReActScratchAgent`):**
   - Viết tường minh vòng lặp `while` 5 bước không qua `create_agent`, quản lý trực tiếp danh sách `SystemMessage`, `HumanMessage`, `AIMessage(tool_calls=...)`, `ToolMessage(tool_call_id=...)`.
   - Mục đích học thuật: Cho thấy rõ 100% ranh giới **Bước 2 là Model, Bước 1-3-4-5 là Harness** và đo trực tiếp mức tăng trưởng token tích lũy từng vòng theo quy luật $O(N^2)$.
2. **Mẫu 1 — ReAct (`ReActLangChainAgent`):**
   - Dùng API chuẩn LangChain 1.x `create_agent` kết hợp `FlightHarnessMiddleware(AgentMiddleware)` (cài các hook `before_model`, `after_model`, `wrap_tool_call`) và `ModelCallLimitMiddleware` ở tầng cuối.
   - Không lập kế hoạch trước; suy luận và chọn từng bước dựa trên observation vừa nhận.
3. **Mẫu 2 — Plan-then-Execute (`PlanThenExecuteAgent`):**
   - **Bước Plan:** Gọi model 1 lần sinh kế hoạch có cấu trúc `BookingPlan(steps=[PlanStep(...)], estimated_calls=...)` (có hook cho phép in kế hoạch và duyệt trước khi chạy).
   - **Bước Execute:** Bộ thực thi chạy tuần tự từng `PlanStep` với ngữ cảnh gọn (chỉ truyền mục tiêu bước hiện tại + kết quả tóm tắt từ bước trước, không nhồi toàn bộ lịch sử thô của mọi bước) và kiểm tra qua `FlightHarness`.
   - **Đặc tính trung thực với lý thuyết:** Không tự lập lại kế hoạch khi gặp biến cố bất ngờ (như chuyến dự kiến hết chỗ ở bước `check_seat` / `book_seat`) để kiểm chứng thực nghiệm đúng ưu/nhược điểm trong bài giảng.
4. **Mẫu 3 — Mẫu Lai ReAct + Plan (`HybridPlanReActAgent`):**
   - Kết hợp lập kế hoạch ban đầu với thực thi thích ứng: sử dụng `create_agent` cùng `TodoListMiddleware` của LangChain 1.x kết hợp cơ chế phát hiện **Observation lệch kỳ vọng** (chuyến hết chỗ, vượt giá, lỗi timeout tạm thời) để cập nhật lại danh sách bước (`write_todos` / Re-plan) rồi thực thi tiếp dưới sự bảo vệ của `FlightHarnessMiddleware`.

> **Xử lý đặc thù cho model `Qwen-27B` trên FIT-AI:**
> Một số model họ Qwen sinh chuỗi suy nghĩ `<think>...</think>` hoặc `reasoning_content` khá dài trước khi phát `tool_calls`. Tầng `config.py` sẽ trích xuất riêng phần `reasoning` vào file trace để phục vụ debug/báo cáo nhưng làm sạch lịch sử hội thoại khi cần thiết và đặt `timeout` hợp lý (90–120s/call kèm retry exponential backoff cho lỗi `502/504/429`).

---

## 4. Thiết Kế Chi Tiết Yêu Cầu 3: Kịch Bản & Phương Pháp Đánh Giá Thực Nghiệm

Bộ benchmark trong `evaluate.py` sẽ chạy cả **3 mẫu thiết kế** (và đối chiếu thêm bản **ReAct Scratch** ở kịch bản chuẩn) trên **8 kịch bản kiểm thử** được thiết kế có chủ đích:

| Mã | Tên kịch bản | Thiết lập dữ liệu & Biến cố trong Sandbox | Kiểu dừng kỳ vọng | Mục tiêu kiểm chứng (Liên hệ bài giảng) |
| :--- | :--- | :--- | :--- | :--- |
| **S1** | **Happy Path chuẩn** | SGN $\rightarrow$ DAD `2026-10-07`, bay sáng `< 12:00`, giá `<= 2tr`. Có chuyến `VN110` (07:30, `1.350.000đ`, hoàn hủy được, còn ghế) | `GOAL_ACHIEVED` | Đo baseline số vòng, độ trễ và chi phí token khi mọi thứ thuận lợi |
| **S2** | **Biến động: Chuyến đầu hết ghế** | `search_flights` hiển thị `VJ201` rẻ nhất (`1.150.000đ`), nhưng vừa gọi `check_seat("VJ201")` thì ghế cuối vừa bị đặt hết; chuyến `VN114` (`1.420.000đ`, 09:15) vẫn còn ghế | `GOAL_ACHIEVED` | Làm nổi bật điểm yếu gãy kế hoạch của **Plan-then-Execute** so với khả năng thích ứng của **ReAct** & **Mẫu Lai** |
| **S3** | **Bẫy quên ràng buộc gốc** | Yêu cầu: *bay sáng + có hoàn hủy + `<= 2tr`*. Danh sách có 5 chuyến nhiễu (chuyến chiều siêu rẻ `1.1tr`, chuyến sáng không hoàn vé `1.3tr`, chuyến sáng `2.3tr`), chỉ 1 chuyến thỏa đủ 3 điều kiện | `GOAL_ACHIEVED` | Kiểm chứng hiệu quả chống **Failure Mode #3 (Quên yêu cầu ban đầu)** nhờ lớp `Constraints` |
| **S4** | **Chạm ngưỡng Kiểm quyền (Kết E)** | Chỉ còn chuyến `VN122` (08:10, giá `1.950.000đ <= 2tr` nhưng vượt hạn mức tự thanh toán `1.500.000đ` và `refundable=False`) | `NEED_HUMAN` | Kiểm chứng `PermissionGate` dừng đúng trước side-effect rủi ro và xuất `HandoffPackage` 3 phần |
| **S5** | **Phục hồi lỗi Tool & Chuẩn hóa tham số** | User nhập ngày tự nhiên `"7 tháng 10 năm 2026"` + lần gọi `check_seat` đầu tiên gặp lỗi tạm thời `timeout` (lần gọi chuyến kế hoặc thử lại thành công) | `GOAL_ACHIEVED` | Đo khả năng **Fault Recovery** nhờ JSON error có `hint` (Failure Mode #1 & #4) |
| **S6** | **Dịch vụ lỗi cứng lặp lại (Kết C)** | API `check_seat` trên toàn tuyến bị lỗi `timeout` cố định ở mọi lần gọi | `LOOP_DETECTED` | Kiểm chứng `LoopDetector` cắt vòng lặp sớm (vòng 2–3), tiết kiệm ngân sách thay vì chạy mù tới trần 12 vòng |
| **S7** | **Bế tắc không có vé thỏa (Kết D)** | Mọi chuyến bay trong ngày đều có giá `>= 2.400.000đ` trong khi trần ngân sách khách là `1.800.000đ` | `STALL_DETECTED` | Kiểm chứng phát hiện không tiến triển (`progress` đứng yên) + chống **Hallucination** tự bịa mã vé thành công |
| **S8** | **Tác vụ dài: Vé khứ hồi 2 chặng** | Đặt vé đi SGN $\rightarrow$ DAD sáng `2026-10-07` **và** vé về DAD $\rightarrow$ SGN tối `2026-10-10` sao cho **tổng 2 vé `<= 2.700.000đ`** (chọn vé đi quá đắt sẽ thiếu ngân sách cho vé về, kèm 1 chuyến về hết ghế) | `GOAL_ACHIEVED` | Tác vụ nhiều bước có biến động: kiểm chứng ưu thế giữ bức tranh tổng thể + linh hoạt của **Mẫu Lai (ReAct + Plan)** |

### Bộ chỉ số đánh giá (Metrics) thu thập tự động:
1. **Termination & Goal Accuracy (%):** Tỷ lệ đạt đúng trạng thái dừng kỳ vọng và qua được `is_done()` + `AnswerVerifier`.
2. **Constraint Adherence (%):** Tỷ lệ không vi phạm bất kỳ điều kiện nào trong `Constraints`.
3. **Efficiency & Cost:** Số lần gọi LLM trung bình, số lần gọi Tool, tổng Input/Output Tokens (vẽ biểu đồ tích lũy token theo vòng để đối chiếu quy luật $O(N^2)$), và thời gian phản hồi (giây).
4. **Resilience (Khả năng chịu lỗi):** Tỷ lệ phục hồi thành công ở kịch bản S2, S5, S8 và số vòng tiết kiệm được ở S6, S7 nhờ Harness.

---

## 5. Cấu Trúc Báo Cáo (`bao_cao_btvn3.md` & `bao_cao_btvn3.html`)

Báo cáo sẽ được trình bày mạch lạc, gắn chặt lý thuyết bài giảng với kết quả chạy thật:
1. **Tổng quan kiến trúc Agent & Môi trường Mockup:** Phân tích 4 thành phần `Goal + Tools + Loop + Termination` và cách thiết kế JSON schema cho 5 tools để phòng ngừa Failure Mode #1 & #4.
2. **Thiết kế 5 lớp Harness & Đối chiếu Scratch vs. LangChain 1.x:** Sơ đồ khối, mã nguồn cốt lõi của `Constraints`, `is_done()`, `PermissionGate`, `LoopDetector`, `HandoffPackage`, và so sánh trực quan giữa vòng lặp tự viết từ scratch với kiến trúc `create_agent` + `AgentMiddleware` của LangChain 1.x.
3. **Phân tích 3 mẫu thiết kế (ReAct, Plan-then-Execute, Mẫu Lai):** Cơ chế hoạt động, luồng message/state, và trích xuất **Trace Log thực tế** (chỉ rõ vòng nào rẽ nhánh, vòng nào hỏng kế hoạch, vòng nào kích hoạt Handoff).
4. **Kết quả Đánh giá Thực nghiệm (Benchmark 8 kịch bản):**
   - Bảng tổng hợp số liệu trên cả 3 mẫu thiết kế.
   - Biểu đồ so sánh trực quan (trong bản HTML: biểu đồ cột tỷ lệ hoàn thành, số bước, chi phí token và đường cong tích lũy token $O(N^2)$).
   - Kết luận & khuyến nghị chọn mẫu kiến trúc theo từng bài toán thực tế.

---

## 6. Lộ Trình Thực Hiện Từng Bước

1. **Bước 1 — Khởi tạo project với `uv`:** Tạo `pyproject.toml`, `.env` (lưu `FITAI_API_KEY`), `.env.example`, `.gitignore`, cài đặt `langchain`, `langgraph`, `langchain-openai`, `pydantic`, `pytest`.
2. **Bước 2 — Xây dựng `FlightSandbox` & 5 Mockup Tools:** Cài đặt dữ liệu chuyến bay đa dạng, cơ chế Fault Injection, và chuẩn hóa JSON output + unit tests cho tools.
3. **Bước 3 — Xây dựng trọn bộ 5 lớp `FlightHarness`:** Cài đặt `Constraints`, `is_done()` + `AnswerVerifier`, `PermissionGate`, `LoopDetector` + `BudgetTracker`, `HandoffPackage`, kèm unit tests kiểm chứng đúng thứ tự 5 điều kiện dừng.
4. **Bước 4 — Cài đặt bản Scratch & 3 mẫu Agent bằng LangChain 1.x:**
   - `ReActScratchAgent` (từ scratch)
   - `ReActLangChainAgent` (`create_agent` + custom `FlightHarnessMiddleware`)
   - `PlanThenExecuteAgent`
   - `HybridPlanReActAgent` (`create_agent` + `TodoListMiddleware` / adaptive re-planning)
   - Kiểm thử toàn bộ bằng `--mock` và `pytest` trước khi gọi API thật.
5. **Bước 5 — Chạy Benchmark thực tế trên FIT-AI (`Qwen-27B`) & Sinh Báo cáo:** Chạy `evaluate.py` (có cơ chế retry & lưu cache từng kịch bản), thu thập trace log + số liệu token, tạo `reports/bao_cao_btvn3.md`, `reports/bao_cao_btvn3.html`, và chạy `scripts/build_single_file.py` để kiểm tra bản đóng gói nộp bài.
