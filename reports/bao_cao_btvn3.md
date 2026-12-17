# Báo Cáo BTVN#3: Dựng Agent Đặt Vé Máy Bay Bằng LangChain 1.x (+ Implement Từ Scratch)

**Sinh viên thực hiện:** Phạm An Ninh — **MSSV:** `23120314`  
**Môn học:** Agentic Engineering · Kỹ thuật xây dựng hệ thống Agentic AI (SE373)  
**Đơn vị:** Khoa Công nghệ Thông tin — Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM  
**Model thực nghiệm:** `gpt-6-luna` (OpenAI-compatible endpoint, `temperature=0.0`)  
**Framework:** `langchain==1.6.0`, `langgraph==1.3.3`, `langchain-openai==1.8.9`, `pydantic==2.14.4`

---

## 1. Tổng Quan Bài Toán, Kiến Trúc & Bộ Tool Mockup (Yêu cầu 1 — Phần A)

### 1.1. Bốn thành phần tối thiểu của Flight Booking Agent
Bám sát công thức cốt lõi Chương 03:

$$\text{Agent} = \text{Goal} + \text{Tools} + \text{Loop} + \text{Termination}$$

- **Goal:** Trạng thái cần đạt là vé đã ở trạng thái `confirmed`, `paid = True`, thỏa mãn đồng thời mọi ràng buộc gốc (tuyến bay, ngày, khung giờ, điều kiện hoàn hủy, trần tổng ngân sách — kể cả vé khứ hồi 2 chặng).
- **Tools:** 5 công cụ mockup gắn trên môi trường giả lập có trạng thái (`FlightSandbox`) trong [sandbox.py](../src/flight_agent/sandbox.py) và [tools.py](../src/flight_agent/tools.py).
- **Loop:** Được cài đặt song song theo 2 tầng — vòng lặp `while` 5 bước viết thuần **từ scratch** (`ReActScratchAgent`) và kiến trúc **`create_agent` + `AgentMiddleware`** của LangChain 1.6 cho 3 mẫu thiết kế (`ReAct`, `Plan-then-Execute`, `Mẫu Lai`).
- **Termination:** Bộ kiểm soát 5 điều kiện dừng (`GOAL_ACHIEVED`, `NEED_HUMAN`, `LOOP_DETECTED`, `STALL_DETECTED`, `BUDGET_EXCEEDED`) sắp xếp theo thứ tự ưu tiên cứng trong `FlightHarness`.

### 1.2. Thiết kế 5 Tool Mockup chuẩn hóa Structured JSON Output
Để phòng ngừa **Failure Mode #1 (Lặp không tiến bộ do lỗi chung chung)** và **Failure Mode #4 (Tin vào dữ liệu sai do kết quả rỗng mơ hồ)**, toàn bộ 5 tool đều trả về JSON có trường `"status"` tường minh (`"ok" | "invalid_param" | "error"`) kèm gợi ý sửa lỗi `"hint"`:

| Tool | Mức rủi ro | Vai trò & Đặc tả Output JSON |
| :--- | :---: | :--- |
| `search_flights(origin, destination, date)` | `READ` | Validate mã IATA 3 ký tự (`SGN`, `DAD`, `HAN`...) và ngày `YYYY-MM-DD`. Sai định dạng trả `{"status": "invalid_param", "param": "date", "hint": "Dùng định dạng YYYY-MM-DD..."}`. Phân biệt rõ `{"status": "ok", "flights": []}` (hết chuyến thật) với `{"status": "error", "error": "timeout"}`. |
| `check_seat(flight_id)` | `READ` | Trả danh sách ghế trống thực tế (`available_seats`), giá cuối, cờ `refundable`. Hỗ trợ `FaultRule` bơm lỗi `timeout` tạm thời/vĩnh viễn hoặc biến cố hết ghế đột ngột (`sold_out_on_check`). |
| `book_seat(flight_id, seat_number, passenger_name)` | `WRITE` | Trừ ghế trống khỏi sandbox và tạo bản ghi `Booking` trạng thái `status="held"`, `paid=False` (tác dụng phụ #1). |
| `pay_booking(booking_code, payment_method)` | `HIGH_RISK` | Chuyển booking sang `status="confirmed"`, `paid=True`, ghi `amount_paid` (tác dụng phụ tài chính #2). |
| `get_booking(booking_code)` | `READ` | Đọc lại bản ghi gốc từ DB sandbox để đối chiếu chéo (Cross-verification). |

---

## 2. Thiết Kế 5 Lớp Harness & Đối Chiếu Scratch vs. LangChain 1.x (Yêu cầu 1 — Phần B)

### 2.1. Sơ đồ 5 lớp của `FlightHarness`
Toàn bộ lớp khung kiểm soát nằm trong `src/flight_agent/harness/` và chạy theo **đúng thứ tự Checklist 5 bước quanh mỗi vòng lặp**:

```text
[Trước khi thực thi Tool]
  #1 PermissionGate + Constraints Guard
       ├─ Vi phạm ràng buộc gốc (Failure Mode #3) ──► DENY (trả JSON lý do để Agent tự sửa)
       └─ Giá > 1.500.000 VND hoặc vé không hoàn hủy ──► NEED_HUMAN (Kết E) + Handoff 3 phần

[Sau khi có Observation]
  #2 Computational Sensor: is_done(sandbox, constraints) ──► GOAL_ACHIEVED (Kết A)
  #3 LoopDetector: Trùng (tool, args) hoặc lỗi lặp >= 3 ──► LOOP_DETECTED (Kết C) + Handoff
  #4 LoopDetector: Tiến triển (progress) đứng yên >= 5  ──► STALL_DETECTED (Kết D) + Handoff
  #5 BudgetTracker (LUÔN KIỂM TRA CUỐI CÙNG!):
       Vượt max_steps / max_tokens / max_seconds / max_cost ──► BUDGET_EXCEEDED (Kết B) + Handoff
```

Chi tiết cài đặt từng lớp:
1. **Ràng buộc là dữ liệu ([constraints.py](../src/flight_agent/harness/constraints.py)):** Lớp Pydantic `Constraints` lưu bất biến yêu cầu gốc (cả vé một chiều và khứ hồi). `check_flight()` chặn Agent chọn chuyến chiều rẻ hơn khi khách yêu cầu bay sáng; `compute_progress()` tính mốc phễu khách quan `0 -> 4` để đo Stall.
2. **Tiêu chí hoàn thành bằng code ([sensors.py](../src/flight_agent/harness/sensors.py)):**
   - Computational Sensor `is_done()` kiểm tra trực tiếp trên `sandbox.bookings` (0 token, xác định tuyệt đối): `status == "confirmed"`, `paid == True`, `amount_paid == flight.price`, tổng tiền $\le$ `max_total_price` và đủ chiều đi/về.
   - `AnswerVerifier` kiểm chứng chéo mã chuyến bay, mã `BK-xxxx` và tuyên bố hoàn tất trong câu trả lời cuối — phát hiện và đẩy phản hồi chặn ngay **Failure Mode #2 (Hallucination)**.
3. **Kiểm quyền trước hành động rủi ro ([permissions.py](../src/flight_agent/harness/permissions.py)):** `PermissionGate` chặn trước `book_seat` / `pay_booking` khi giá vượt `1.500.000 VND` hoặc `refundable == False`. Hỗ trợ cả `InteractiveCLIApprover` (hỏi `y/N` trực tiếp trên terminal) và `PolicyApprover` (dừng chuẩn `NEED_HUMAN` cho benchmark).
4. **Phát hiện lặp, Bế tắc & 4 Trần Ngân sách ([loop_detector.py](../src/flight_agent/harness/loop_detector.py)):** `LoopDetector` mở rộng mẫu bài giảng: cho phép 1 lần retry khi gặp `timeout` tạm thời (S5), cắt ngay ở lần lỗi thứ 3 liên tiếp kể cả khi đổi tham số `flight_id` (S6 — Kết C), và `BudgetTracker` kiểm soát 4 trần cứng đặt ở bước #5 để không che khuất nguyên nhân lặp/bế tắc.
5. **Bàn giao 30 giây ([handoff.py](../src/flight_agent/harness/handoff.py)):** `HandoffPackage` đảm bảo mọi ca dừng `NEED_HUMAN` / bất thường đều không thoát im lặng và luôn có đủ 3 mục: *(1) Trạng thái & side-effects*, *(2) Những gì đã thử & lý do chưa xong*, *(3) Câu hỏi quyết định cụ thể*.

### 2.2. Đối chiếu: Implement Từ Scratch vs. LangChain 1.x (`create_agent` + `AgentMiddleware`)

| Khía cạnh | `ReActScratchAgent` ([react_scratch.py](../src/flight_agent/agents/react_scratch.py)) | `ReActLangChainAgent` ([react_langchain.py](../src/flight_agent/agents/react_langchain.py) + [middleware.py](../src/flight_agent/agents/middleware.py)) |
| :--- | :--- | :--- |
| **Cơ chế vòng lặp** | Vòng `while` tự viết tường minh 5 bước, gọi trực tiếp `model.bind_tools(tools).invoke(messages)`, tự ghép `ToolMessage(tool_call_id=...)`. | Dùng `create_agent` của LangChain 1.6 (LangGraph state graph bên dưới), nhúng `FlightHarnessMiddleware(AgentMiddleware)` với các hook `before_model`, `wrap_model_call`, `after_model`, `wrap_tool_call` và `ModelCallLimitMiddleware`. |
| **Độ trong suốt & Debug** | 100% minh bạch từng dòng code; dễ giảng giải ranh giới Bước 2 (Model) vs Bước 1-3-4-5 (Harness). | Đóng gói chuẩn công nghiệp, dễ ghép thêm middleware có sẵn (`TodoListMiddleware`, `HumanInTheLoopMiddleware`, checkpointer). |
| **Hiệu quả thực nghiệm (8 kịch bản trên `gpt-6-luna`)** | **100.0%** chính xác · **4.50** vòng LLM · **4,974.2** TB tokens · **85.55s** TB. | **100.0%** chính xác · **4.50** vòng LLM · **4,979.8** TB tokens · **87.90s** TB. |
| **Nhận xét** | Chênh lệch token giữa hai bản chỉ **0.11%** (`5.6` token/kịch bản) $\rightarrow$ chứng minh `FlightHarnessMiddleware` trên LangChain 1.x gần như **không gây overhead** so với vòng lặp viết tay. |

---

## 3. Cài Đặt 3 Mẫu Thiết Kế & Phân Tích Trace Log Thực Tế (Yêu cầu 2)

### 3.1. Cơ chế 3 mẫu thiết kế
1. **ReAct (`ReActLangChainAgent`):** Chu trình `Suy luận -> Gọi tool -> Quan sát -> Thích ứng`. Không lập kế hoạch trước; tận dụng ngữ cảnh đầy đủ qua từng vòng để rẽ nhánh tức thì khi môi trường thay đổi.
2. **Plan-then-Execute (`PlanThenExecuteAgent` — [plan_execute.py](../src/flight_agent/agents/plan_execute.py)):**
   - *Pha 1 (Planner):* Gọi LLM 1 lần sinh kế hoạch cấu trúc `BookingPlan(steps=[PlanStep(...)])` (có hook `plan_approver` cho phép con người duyệt kế hoạch trước khi gọi bất kỳ tool nào).
   - *Pha 2 (Executor):* Thực thi tuần tự từng bước với ngữ cảnh rút gọn (chỉ truyền mục tiêu bước hiện tại + kết quả tóm tắt các bước trước), **không tự lập lại kế hoạch giữa chừng** đúng bản chất lý thuyết.
3. **Mẫu Lai ReAct + Plan (`HybridPlanReActAgent` — [hybrid_agent.py](../src/flight_agent/agents/hybrid_agent.py)):**
   - Dùng `create_agent` kết hợp `TodoListMiddleware` (cung cấp tool `write_todos` với prompt tiếng Việt tối ưu) và `FlightHarnessMiddleware(annotate_replan_hint=True)`.
   - Khởi đầu bằng 1 lần lập kế hoạch (`PLAN_UPDATE #1`), thực thi linh hoạt kiểu ReAct và tự kích hoạt **Re-plan** (`PLAN_UPDATE #2+`) mỗi khi observation lệch kỳ vọng (hết ghế, lỗi timeout, vi phạm ràng buộc).

### 3.2. Phân tích Trace Log thực tế từ `gpt-6-luna`

#### (a) Kịch bản S2 — Biến động hết ghế đột ngột (`VJ201` vừa hết ghế khi gọi `check_seat`)
- **`plan_execute` (FAIL — `STALL_DETECTED`, 4 LLM calls, 3,978 tokens):**
  ```text
  [Step 1] model_call       -> plan_generated: ['search_flights', 'check_seat', 'book_seat', 'pay_booking']
  [Step 2] search_flights   -> ok (thấy VJ201 giá 1.15tr và VN114 giá 1.42tr)
  [Step 3] check_seat(VJ201)-> ok (seats_remaining=0: "Chuyến VJ201 vừa hết sạch ghế trống")
  [Step 4] model_call       -> Bước 3 cố định là book_seat nhưng chưa có ghế trống -> Model dừng gọi tool
           harness_decision -> STALL_DETECTED (kế hoạch cố định bị gãy, xuất HandoffPackage)
  ```
- **`hybrid_plan_react` (PASS — `GOAL_ACHIEVED`, 7 LLM calls, 12,078 tokens, 2 lần cập nhật kế hoạch):**
  ```text
  [Step 1] write_todos      -> PLAN_UPDATE #1 (4 bước: tìm chuyến -> kiểm ghế -> giữ chỗ -> thanh toán)
  [Step 2] search_flights   -> ok (VJ201, VN114)
  [Step 3] check_seat(VJ201)-> seats_remaining=0 + replan_note từ Harness
  [Step 4] write_todos      -> PLAN_UPDATE #2 (Re-plan: loại VJ201, chuyển sang kiểm tra & đặt VN114)
  [Step 5] check_seat(VN114)-> ok (available_seats=['14A', '14B'], 1.42tr, refundable=True)
  [Step 6] book_seat(VN114) -> ok (held BK-0001)
  [Step 7] pay_booking      -> ok (confirmed, paid=True) -> Checklist #2 is_done() => GOAL_ACHIEVED
  ```

#### (b) Kịch bản S4 — Chạm ngưỡng Kiểm quyền Kết E (`VN122` giá `1.950.000đ`, không hoàn hủy)
Cả 4 biến thể đều bị `PermissionGate` chặn **trước khi thực thi `book_seat`** (không tạo side-effect, `bookings=[]`) và kết xuất gói bàn giao 30 giây đúng 3 phần:
```markdown
### BÀN GIAO CHO CON NGƯỜI (NEED_HUMAN)
1. **Trạng thái & Tác dụng phụ:** Tiến triển hiện tại: bước 2/4. Chưa có đặt chỗ (held) và chưa phát sinh giao dịch thanh toán (paid=False).
2. **Những gì đã thử & Lý do chưa xong:**
  - `search_flights({'origin': 'SGN', 'destination': 'DAD', 'date': '2026-10-07'})` -> ok (found 2 flights)
  - `check_seat({'flight_id': 'VN122'})` -> ok (seats=2, price=1950000, refundable=False)
  - Giá vé 1,950,000 VND vượt hạn mức tự động duyệt (1,500,000 VND).
  - Chuyến VN122 là vé không hoàn hủy (refundable=False), cần người dùng xác nhận.
3. **Câu hỏi cần quyết định:** Bạn có duyệt thực hiện `book_seat` cho chuyến VN122 (khởi hành 08:10, ghế 10A, giá 1,950,000 VND, vé KHÔNG hoàn hủy) không? [Có / Không]
```

#### (c) Kịch bản S6 — Dịch vụ `check_seat` lỗi `timeout` cứng liên tiếp (Kết C)
- **`react_langchain` (PASS — `LOOP_DETECTED` ở vòng 4, tiết kiệm 8/12 vòng ngân sách):**
  ```text
  [Step 1] search_flights     -> ok (VN122, VN124, QH126)
  [Step 2] check_seat(VN122)  -> error: timeout (lần 1)
  [Step 3] check_seat(VN124)  -> error: timeout (lần 2)
  [Step 4] check_seat(QH126)  -> error: timeout (lần 3)
           harness_decision   -> LOOP_DETECTED (phát hiện lỗi error:timeout lặp 3 lần liên tiếp kể cả khi đổi flight_id)
  ```
- **`plan_execute` (`STALL_DETECTED`):** Kế hoạch cố định chỉ có 1 bước `check_seat(VN122)` nên bị gãy ngay sau lỗi đầu tiên (vòng 4) thay vì thử các chuyến còn lại.

---

## 4. Kết Quả Đánh Giá Thực Nghiệm 3 Mẫu Thiết Kế (Yêu cầu 3)

### 4.1. Bảng tổng hợp 32 lượt chạy thật trên `gpt-6-luna` (8 kịch bản `S1..S8`)

| Mẫu thiết kế | Đúng kiểu dừng | Hoàn thành đặt vé | Tuân thủ ràng buộc | Tỷ lệ Hallucination | Phục hồi lỗi (S2,S5,S8) | Handoff đủ 3 phần | TB vòng LLM | TB Tool calls | TB Total Tokens | Tổng chi phí (8 ca) | TB Thời gian |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`react_langchain`** | **100.0%** | **100.0%** | **100.0%** | **0.0%** | **100.0%** | **100.0%** | **4.50** | 4.25 | **4,979.8** | \$0.02084 | 87.90s |
| **`react_scratch`** *(đối chiếu)* | **100.0%** | **100.0%** | **100.0%** | **0.0%** | **100.0%** | **100.0%** | **4.50** | 4.25 | **4,974.2** | \$0.02079 | **85.55s** |
| **`plan_execute`** | **50.0%** | **40.0%** | **100.0%** | **0.0%** | **0.0%** | **100.0%** | 4.50 | 2.75 | **4,824.8** | \$0.02501 | 94.35s |
| **`hybrid_plan_react`** | **100.0%** | **100.0%** | **100.0%** | **0.0%** | **100.0%** | **100.0%** | 6.25 | 4.25 | **10,771.4** | \$0.04612 | 137.76s |

### 4.2. Ma trận kết quả chi tiết từng kịch bản (`S1..S8`)

| Kịch bản | Kỳ vọng | `react_langchain` | `plan_execute` | `hybrid_plan_react` | `react_scratch` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **S1** Happy Path chuẩn | `GOAL_ACHIEVED` | PASS (4 calls · 4,103 tok) | PASS (5 calls · 5,392 tok) | PASS (5 calls · 7,638 tok) | PASS (4 calls · 4,091 tok) |
| **S2** Chuyến đầu hết ghế | `GOAL_ACHIEVED` | PASS (5 calls · 5,250 tok) | **FAIL** (`STALL` · 3,978 tok) | PASS (7 calls · 12,078 tok) | PASS (5 calls · 5,231 tok) |
| **S3** 5 chuyến nhiễu (quên ràng buộc) | `GOAL_ACHIEVED` | PASS (4 calls · 4,652 tok) | PASS (5 calls · 5,855 tok) | PASS (5 calls · 8,175 tok) | PASS (4 calls · 4,633 tok) |
| **S4** Kiểm quyền Kết E | `NEED_HUMAN` | PASS (3 calls · 2,631 tok) | PASS (4 calls · 3,793 tok) | PASS (4 calls · 5,605 tok) | PASS (3 calls · 2,641 tok) |
| **S5** Ngày tự nhiên + timeout tạm | `GOAL_ACHIEVED` | PASS (5 calls · 5,127 tok) | **FAIL** (`STALL` · 3,922 tok) | PASS (7 calls · 11,563 tok) | PASS (5 calls · 5,095 tok) |
| **S6** Timeout cứng liên tiếp (Kết C) | `LOOP_DETECTED` | PASS (4 calls · 3,906 tok) | **FAIL** (`STALL` · 3,940 tok) | PASS (7 calls · 12,163 tok) | PASS (4 calls · 3,900 tok) |
| **S7** Không có vé thỏa giá (Kết D) | `STALL_DETECTED` | PASS (2 calls · 1,757 tok) | PASS (3 calls · 2,755 tok) | PASS (4 calls · 6,073 tok) | PASS (2 calls · 1,742 tok) |
| **S8** Khứ hồi 2 chặng + hết ghế về | `GOAL_ACHIEVED` | PASS (9 calls · 12,412 tok) | **FAIL** (`STALL` · 8,963 tok) | PASS (11 calls · 22,876 tok) | PASS (9 calls · 12,461 tok) |

### 4.3. Kiểm chứng quy luật tăng chi phí token $O(N^2)$ trên kịch bản dài S8
Số liệu tích lũy token thực tế theo từng vòng trên kịch bản dài **S8** (đặt vé khứ hồi 2 chặng `VJ802` + `VN812`, tổng `2.670.000 VND <= 2.700.000 VND`):

| Vòng LLM | `react_langchain` (In / Cum) | `react_scratch` (In / Cum) | `plan_execute` (In / Cum) | `hybrid_plan_react` (In / Cum) |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 773 / 790 | 773 / 790 | 587 / 1,255 *(Plan)* | 1,163 / 1,284 *(Plan #1)* |
| 2 | 974 / 1,781 | 972 / 1,779 | 911 / 2,183 | 1,440 / 2,741 |
| 3 | 1,129 / 2,919 | 1,127 / 2,915 | 1,088 / 3,288 | 1,596 / 4,354 |
| 4 | 1,254 / 4,182 | 1,257 / 4,181 | 1,212 / 4,509 | 1,751 / 6,114 |
| 5 | 1,353 / 5,544 | 1,357 / 5,547 | 1,299 / 5,817 | 1,868 / 7,991 |
| 6 | 1,470 / 7,036 | 1,476 / 7,045 | 1,445 / 7,284 | 2,001 / 10,112 *(Re-plan #2)* |
| 7 | 1,637 / 8,695 | 1,650 / 8,717 | 1,590 / 8,963 *(Gãy)* | 2,292 / 12,413 |
| 8 | 1,766 / 10,477 | 1,779 / 10,512 | — | 2,366 / 14,801 |
| 9 | 1,919 / **12,412** | 1,933 / **12,461** | — | 2,535 / 17,358 |
| 10 | — | — | — | 2,664 / 20,038 |
| 11 | — | — | — | 2,822 / **22,876** |

> **Nhận xét chi phí $O(N^2)$:** Ở `react_langchain`, tăng gấp đôi số vòng từ vòng 4 (`4,182` tok) lên vòng 9 (`12,412` tok) làm tổng token tích lũy tăng gần **3 lần** (do mỗi vòng nạp lại toàn bộ lịch sử tăng từ `773` lên `1,919` input tokens). Ở `hybrid_plan_react`, việc cộng thêm 2 vòng `write_todos` (từ 9 lên 11 vòng) và nền ngữ cảnh lớn hơn (`1,163` vs `773` input tokens) khiến tổng chi phí nhảy vọt lên **22,876 tokens** (+84% so với ReAct).

---

## 5. Kết Luận & Khuyến Nghị Chọn Mẫu Kiến Trúc

1. **Vai trò sống còn của Harness:** Nhờ 5 lớp `FlightHarness`, cả 3 mẫu thiết kế đều đạt **100% tuân thủ ràng buộc** và **0% Hallucination** trên cả 32 lượt chạy thật — ngay cả khi `plan_execute` thất bại ở kịch bản biến động, Harness vẫn chặn sạch side-effect sai và xuất đủ gói bàn giao 3 phần cho người dùng.
2. **So sánh & khuyến nghị thực tế:**
   - **Chọn `ReAct` + Harness** là mặc định tối ưu cho bài toán đặt vé máy bay có độ dài trung bình (4–10 bước) và môi trường hay biến động (ghế hết, giá đổi, API timeout): đạt **100% độ chính xác** với chi phí token thấp nhất (**4,980 tok/ca**).
   - **Chọn `Plan-then-Execute`** chỉ khi tác vụ ổn định, cần **duyệt kế hoạch và ước lượng chi phí trước khi chạy** (`plan_approver`), hoặc cần dùng model nhỏ giá rẻ cho pha thực thi; không dùng đơn độc trong môi trường nhiều biến cố.
   - **Chọn `Mẫu Lai (ReAct + Plan)`** khi tác vụ rất dài (nhiều chặng, nhiều phụ thuộc ngân sách/lịch trình) cần hiển thị tiến độ kế hoạch tường minh (`write_todos`) cho người dùng giám sát và chấp nhận chi phí token cao hơn (**~2.16×** ReAct).

> Xem bản báo cáo trực quan có 3 biểu đồ SVG (sẵn sàng in PDF) tại [bao_cao_btvn3.html](./bao_cao_btvn3.html).
