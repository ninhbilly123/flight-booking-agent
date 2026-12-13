# Tóm Tắt Bài Giảng: Agentic Engineering - Chương 03: Agent Fundamentals

**Môn học:** Agentic Engineering · Kỹ thuật xây dựng hệ thống Agentic AI\
**Đơn vị:** Khoa Công nghệ Thông tin - Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM\
**Giảng viên:** ThS. Phạm Hoàng Hải, ThS. Ngô Ngọc Đăng Khoa

**Mục tiêu buổi học:** Dựng được vòng lặp agent có điều kiện dừng kiểm chứng được, và đọc trace để chỉ ra chỗ hỏng.

---

## Phần 01: Vòng Lặp Agent (Agent Loop)

### 1. Định nghĩa và đặc tính của Agent

* **Định nghĩa:** Phần mềm có khả năng tự chủ hoạt động, đưa ra quyết định để đạt mục tiêu mà không cần con người can thiệp liên tục.
* **Ba đặc tính cốt lõi:**
  * **Tự chủ (Autonomous):** Tự quản lý và quyết định bước đi tiếp theo.
  * **Chủ động (Proactive):** Tự lên kế hoạch và khởi xướng hành động.
  * **Phản ứng (Reactive):** Nhận thức môi trường và thích ứng kịp thời.
* **Ví dụ:** *"Tìm vé máy bay $\rightarrow$ chuyến đầu hết chỗ $\rightarrow$ agent xem kết quả và chọn tìm chuyến khác."*

### 2. Bốn thành phần tối thiểu

$$
\text{Agent} = \text{Goal} + \text{Tools} + \text{Loop} + \text{Termination}
$$

1. **Goal (Mục tiêu):** Mô tả **trạng thái cần đạt**, không phải danh sách các bước cần làm.
   * *Không phải Goal:* "Tóm tắt đoạn văn này" (một lệnh một bước, không cần vòng lặp).
   * *Là Goal:* "Tìm commit làm hỏng `test_checkout` và mở issue".
2. **Tools (Công cụ):** Các hàm bên ngoài mà model gọi được qua giao thức *tool calling* (gồm tên, mô tả và schema tham số). Nếu không có tool, model chỉ sinh văn bản.
3. **Loop (Vòng lặp):** Chu trình đưa kết quả của hành động vừa thực hiện trở lại làm đầu vào cho lần suy luận kế tiếp. Một lần gọi tool đơn lẻ chưa phải là agent.

   $$
   \text{Gọi tool} \rightarrow \text{Sinh thêm dữ liệu} \rightarrow \text{Quan sát/Đánh giá} \rightarrow \text{Lặp/Dừng}
   $$
4. **Termination (Điều kiện dừng):** Cơ chế quyết định chạy tiếp hay dừng lại (gồm điều kiện hoàn thành và các giới hạn cứng). **Thiếu termination là tốn kém nhất**, khiến agent không có điểm kết thúc và chi phí không có trần.

### 3. Phân loại: Agent truyền thống vs AI Agent

Câu hỏi phân loại cốt lõi: **Bước tiếp theo do ai quyết định?**

* **Chain (Chuỗi):** Lập trình viên quyết định cứng luồng đi ($\text{Input} \rightarrow \text{Bước 1} \rightarrow \text{Bước 2} \rightarrow \text{Output}$).
* **Workflow (Luồng điều hướng):** Model chọn nhánh trong một tập có sẵn ($\text{Input} \rightarrow \text{Router} \rightarrow \text{Nhánh A / Nhánh B} \rightarrow \text{Output}$).
* **AI Agent:** Model tự quyết định bước tiếp theo lúc chạy ($\text{Goal} \leftrightarrow \text{Model chọn bước} \leftrightarrow \text{Tool} \rightarrow \text{Output}$).

### 4. Ranh giới giữa Model và Harness

Vòng lặp AI Agent gồm 5 bước, trong đó **chỉ bước 02 là của Model**, 4 bước còn lại thuộc về **Harness** (phần code khung do lập trình viên viết):

1. **\[Harness\] Dựng ngữ cảnh (Context):** Tổng hợp prompt, lịch sử hội thoại, observation.
2. **\[Model\] Đề xuất tool:** Đọc context và sinh lời gọi `tool_calls`.
3. **\[Harness\] Gọi tool:** Parse, validate tham số và thực thi hàm.
4. **\[Harness\] Ghi kết quả (State):** Lưu lại `observation` vào state.
5. **\[Harness\] Xét điều kiện dừng:** Quyết định 1 trong 3 hành động: **Lặp tiếp**, **Chờ người**, hoặc **Thoát**.

### 5. Quản lý State và Chuẩn hóa Observation

* **Tool call là dữ liệu:** Được liên kết qua `id` trong lịch sử hội thoại:
  * `AIMessage`: `tool_calls=[{"name": "weather_forecast", "args": {"town": "Quy Nhơn"}, "id": "call_w1"}]`
  * `ToolMessage`: `tool_call_id="call_w1"`, `content='{"weather": "nắng"}'`
* **Chuẩn hóa Structured-output:** Observation trả về cho LLM nên được làm sạch dưới dạng JSON có cấu trúc thay vì dữ liệu thô gây nhiễu.
  * *Output kém (HTML thô):* `<div id="mw-content"><p>Nha Trang, thuộc <b><a rel="nofollow" href="/wiki/Khanh_Hoa">Khánh Hoà</a></b>, nổi tiếng với bãi biển dài...`
  * *Output tốt (JSON):* `{"town": "Nha Trang", "weather": "nắng", "temperature": 31}`

### 6. Chi phí của lịch sử và Ngân sách vòng lặp

* **Quy luật tăng chi phí:** Mỗi vòng lặp đều phải nạp lại toàn bộ lịch sử từ đầu, mà lịch sử lại dài thêm sau mỗi vòng. Do đó, **tổng chi phí token tăng theo bình phương số vòng lặp ($O(N^2)$)** — gấp đôi số vòng thì chi phí tăng khoảng 4 lần.
  * *Ví dụ minh họa (3.000 token nền + 500 token mỗi vòng):* Vòng 1 tốn 3k; Vòng 2 tích lũy 6,5k; Vòng 3 là 10,5k; Vòng 4 là 15k; Vòng 5 là 20k; Vòng 6 là 25,5k; Vòng 7 là 31,5k; Vòng 8 lên tới 38k token.
* **4 Giới hạn cứng (Ngân sách vòng lặp):**
  1. **Bước:** Tối đa bao nhiêu vòng lặp.
  2. **Token:** Tối đa bao nhiêu token cho cả phiên.
  3. **Thời gian:** Tối đa bao nhiêu giây.
  4. **Chi phí:** Trần tiền tệ tối đa cho một tác vụ.

---

## Phần 02: ReAct và Các Mẫu Suy Luận

### 1. ReAct (Reasoning + Acting)

* **Nguồn gốc:** Yao và cộng sự (2022). Đây là mẫu kiến trúc suy luận cốt lõi, không phải một thư viện hay model cụ thể.
* **Chu trình:** $\text{Suy luận (Reasoning)} \rightarrow \text{Hành động (Acting)} \rightarrow \text{Quan sát (Observation)} \rightarrow \text{Suy luận tiếp}$.
* **So sánh 3 cách tổ chức suy luận:**
  * *Chain of Thought (CoT):* Suy luận nhiều bước nhưng không tương tác với môi trường ngoài.
  * *Action only:* Gọi hành động trực tiếp, không có bước suy luận tường minh.
  * *ReAct:* Kết hợp suy luận, hành động và cập nhật quan sát từ môi trường liên tục.
* **Vì sao ReAct hiệu quả hơn?**
  1. Dữ kiện thực tế từ môi trường đi vào giữa chuỗi suy luận thay vì chỉ dựa vào trí nhớ model.
  2. Hướng đi được điều chỉnh linh hoạt sau mỗi quan sát.
  3. Trace ghi lại từng vòng giúp dễ dàng chẩn đoán khi sai.
* **Ví dụ vòng lặp đặt vé máy bay (Goal: *"đặt giúp tôi một vé bay"*):**
  * *Vòng 1:* Tìm chuyến bay $\rightarrow$ Quan sát: *12 chuyến phù hợp*.
  * *Vòng 2:* Kiểm tra ghế $\rightarrow$ Quan sát: *trống thứ ba $\rightarrow$ thứ năm*.
  * *Vòng 3:* Quyết định `book_seat(thu_3)` $\rightarrow$ Hành động gọi tool $\rightarrow$ Quan sát: *đã xác nhận, mã 4XJ2* $\rightarrow$ Xong. (Kích thước ngữ cảnh tích lũy tới vòng 3 đạt \~4.100 token).

### 2. Plan-then-Execute

* **Cơ chế:** Gọi model một lần để sinh trọn bộ kế hoạch nhiều bước $\rightarrow$ (Tùy chọn: Con người duyệt/từ chối kế hoạch) $\rightarrow$ Thực thi tuần tự từng bước theo kế hoạch.
* **Ưu điểm (Pros):**
  * Nhìn thấy trước toàn bộ kế hoạch để duyệt và ước lượng chi phí.
  * Giữ vững định hướng với tác vụ dài.
  * Tiết kiệm chi phí, hỗ trợ chạy song song và có thể dùng model nhỏ cho bước thực thi.
* **Nhược điểm (Cons):**
  * Thiếu linh hoạt khi tình huống thay đổi bất ngờ.
  * Lỗi ở bước đầu sẽ làm hỏng toàn bộ các bước sau.
  * Tốn thời gian ban đầu để lập kế hoạch.

### 3. Mẫu lai (ReAct + Plan) và Reflection

* **Mẫu lai (ReAct + Plan):** Lập kế hoạch $\rightarrow$ Thực thi $k$ bước $\rightarrow$ Kiểm tra xem *Observation có đổi đáng kể không?* Nếu có thì lập lại kế hoạch; nếu không thì tiếp tục cho đến khi xong. (LangChain 1.x hỗ trợ qua `TodoListMiddleware`).
* **Reflection (Tự phản tỉnh):** LLM sinh bản nháp $\rightarrow$ LLM tự soi và chấm bản nháp dựa trên tiêu chí (chính xác, logic, văn phong) $\rightarrow$ Nếu chưa đạt thì góp ý và sửa lại cho đến khi đạt.

### 4. Bảng tổng hợp chọn mẫu kiến trúc

| Mẫu | Chọn khi | Rủi ro chính |
| :--- | :--- | :--- |
| **ReAct** | Không đoán được trước số bước cần thực hiện | Lặp vô hạn, trôi mục tiêu ban đầu |
| **Plan-then-execute** | Cần duyệt kế hoạch và chi phí trước khi chạy | Kế hoạch nhanh lỗi thời nếu môi trường đổi |
| **Mẫu lai (ReAct + Plan)** | Tác vụ dài, môi trường có sự biến động | Khó debug và theo dõi hơn |
| **Reflection** | Có tín hiệu kiểm chứng đầu ra rõ ràng | Nhân đôi chi phí chạy và thời gian |

### 5. Khởi tạo Agent với LangChain 1.0 & Lưu ý về Tool

* Từ bản phát hành LangChain/LangGraph 1.0 (22/10/2025), API chuẩn là `create_agent` trong `langchain.agents`:

  ```python
  agent = create_agent(
      model=os.environ["SE373_MODEL"],
      tools=TOOLS,
      system_prompt="Chỉ dùng tool để lấy thông tin, kể cả tên điểm đến.",
      middleware=[ModelCallLimitMiddleware(run_limit=8, exit_behavior="end")],
  )
  result = agent.invoke({"messages": [{"role": "user", "content": CAU_HOI}]})
  ```
* **Bài học thực nghiệm (Demo 1): Có tool chưa chắc agent dùng tool.** Nếu thiếu `system_prompt` ép buộc, agent có thể lấy tên thành phố (Nha Trang, Đà Nẵng) từ trí nhớ sẵn có để gọi thẳng `weather_forecast` thay vì gọi `search_travel_info` trước.

---

## Phần 03: Điều Kiện Dừng (Termination Condition)

### 1. Năm điều kiện dừng trong Agent Loop

| \# | Kiểu dừng | Ai phát hiện | Phân loại | Ví dụ minh họa (Bài toán đặt vé) |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **Đạt mục tiêu** | Model (thôi gọi tool) | Bình thường | **Kết A:** Vé `confirmed`, đã thanh toán thành công. |
| **2** | **Hết ngân sách** | Harness đếm | Bất thường | **Kết B:** Dò hết 12 chuyến đều trên 2 triệu, chạm trần 12 vòng. |
| **3** | **Phát hiện lặp** | Harness so sánh | Bất thường | **Kết C:** Gọi `check_seat("VN122")` bị lỗi timeout 3 lần liên tiếp. |
| **4** | **Bế tắc (Stall)** | Harness đo tiến triển | Bất thường | **Kết D:** Đổi hướng tìm 6 vòng (đổi ngày, đổi hãng, đổi sân bay) nhưng số ràng buộc thỏa mãn vẫn đứng yên ở mức `1/2`. |
| **5** | **Cần con người** | Harness kiểm quyền | Bình thường | **Kết E:** Vé không hoàn hủy và giá 1.950.000đ vượt hạn mức 1.500.000đ $\rightarrow$ Dừng chờ duyệt. |

* **Lưu ý chi tiết:**
  * *Đạt mục tiêu* là kiểu duy nhất mong muốn nhưng cũng nguy hiểm nhất nếu model tự tưởng đã xong mà không có code kiểm chứng.
  * *Hết ngân sách* (LangGraph báo `GraphRecursionError`, LangChain dùng `ModelCallLimitMiddleware`) phải được kiểm tra **cuối cùng** trong checklist. Nếu đặt lên đầu, mọi lỗi lặp hay bế tắc đều bị quy thành "hết ngân sách" làm mất thông tin chẩn đoán.
  * *Dừng bất thường* tuyệt đối không được im lặng thoát, phải ghi log và trả kết quả dở dang cho người dùng.

### 2. Checklist Harness chạy quanh mỗi vòng lặp

1. **\[Trước khi thực thi tool\]** Kiểm tra quyền hạn hành động $\rightarrow$ Nếu vượt quyền: dừng kiểu **Cần con người** (bình thường).
2. **\[Sau khi có observation\]** Kiểm tra tiêu chí hoàn thành $\rightarrow$ Nếu đạt: dừng kiểu **Đạt mục tiêu** (bình thường).
3. **\[Sau khi có observation\]** So sánh `(tool, args)` với các vòng trước $\rightarrow$ Nếu trùng: dừng kiểu **Phát hiện lặp** (bất thường).
4. **\[Sau khi có observation\]** Đo đại lượng tiến triển của bài toán $\rightarrow$ Nếu đứng yên: dừng kiểu **Bế tắc** (bất thường).
5. **\[Sau khi có observation\]** Kiểm tra vòng, token, thời gian, tiền $\rightarrow$ Nếu chạm trần: dừng kiểu **Hết ngân sách** (bất thường).

### 3. Tiêu chí hoàn thành & Cách cài đặt (Sensors)

* **So sánh hai loại Sensor (theo Martin Fowler / Böckeler, 04/2026):**
  * **Sensor Computational (Ưu tiên tối đa):** Dùng code xác định (test, linter, type checker, biểu thức logic). Chạy trong mili giây, kết quả chắc chắn, tốn 0 token.
  * **Sensor Inferential:** Dùng một model khác để chấm điểm output. Không xác định, tốn thêm chi phí, chỉ dùng khi không thể đo bằng máy móc.
* **Tiêu chí hoàn thành khách quan (Ví dụ đặt vé):**

  ```python
  get_booking(code).status == "confirmed" and paid == True \
  and price <= 2_000_000 \
  and depart_date == "2026-10-07" and depart_time < "12:00"
  ```
* **Bốn dạng tiêu chí kiểm chứng được:**
  1. *Vị từ chạy bằng code:* `pytest` exit code 0, HTTP 200, trạng thái DB khớp.
  2. *Schema hợp lệ:* Output parse được qua Pydantic model.
  3. *Kiểm chứng chéo:* Agent báo đã tạo issue thì gọi API đọc lại; giá trong `get_booking` khớp với giá ở `check_seat`.
  4. *Người duyệt:* Áp dụng khi 3 cách trên không bao quát được (ví dụ hành động rủi ro cao).

### 4. Phát hiện lặp (Loop Detection) & Code mẫu

* **Ba tín hiệu phát hiện lặp:**
  1. *Trùng action:* Cùng cặp `(tool, args)` xuất hiện lại trong cửa sổ vài vòng gần nhất (Lưu ý: so `(tool, args)`, không so observation vì polling chờ trạng thái là hợp lệ).
  2. *Trùng observation:* Tham số gọi khác nhau nhưng kết quả nhận về giống hệt nhau.
  3. *Không tiến triển (Stall):* Một đại lượng đo tiến độ của bài toán (ví dụ: số test còn fail, số ràng buộc đã thỏa) đứng yên qua $N$ vòng.
* **Code mẫu `LoopDetector` (Framework không có sẵn, phải tự viết):**

  ```python
  from collections import deque
  
  class LoopDetector:
      def __init__(self, window=6, repeat_k=2, stall_n=5):
          self.recent = deque(maxlen=window)  # Chỉ so sánh trong cửa sổ gần
          self.k, self.n, self.last, self.stall = repeat_k, stall_n, None, 0
  
      def check(self, tool, args, progress):
          fp = (tool, repr(sorted(args.items())))
          if self.recent.count(fp) + 1 >= self.k:
              return "LOOP"
          self.recent.append(fp)
          self.stall = self.stall + 1 if progress == self.last else 0
          self.last = progress
          return "STALL" if self.stall >= self.n else None
  ```

### 5. Quy tắc Bàn giao cho con người (Handoff - Lớp thứ 12 của Harness)

*"Bàn giao tốt là bàn giao mà người nhận trả lời được trong 30 giây."* Cần cung cấp đủ 3 thông tin:

1. **Trạng thái:** Đã làm tới đâu, hành động nào đã gây tác dụng phụ (side-effects).
2. **Những gì đã thử:** Hướng nào đã hỏng và lý do tại sao hỏng.
3. **Câu hỏi cụ thể:** Ví dụ *"Dùng bảng `orders` hay `orders_v2`?"* hoặc *"Duyệt đặt ghế 12A giá 1.950.000đ vé không hoàn không?"*.

---

## Phần 04: Agent Debugging

### 1. Quy trình 4 bước Debug Agent

1. **Bước 01 - Tái hiện:** Chạy lại với đúng đầu vào cũ, lưu toàn bộ nhật ký (trace log) từng bước.
2. **Bước 02 - Khoanh vùng:** Tìm **vòng lặp sai đầu tiên**. Tuyệt đối không chỉ nhìn vào kết quả cuối cùng.
3. **Bước 03 - Xác định loại lỗi (Failure Mode):** Đối chiếu với 4 dấu hiệu đặc trưng để phân loại.
4. **Bước 04 - Đặt kiểm tra (Harness):** Thêm code chặn ngay tại vòng bị lỗi và chạy lại để xác nhận giả thuyết.

### 2. Bốn Failure Modes thường gặp & Cách xử lý

| \# | Tên loại lỗi | Dấu hiệu trong Log | Tình huống minh họa | Giải pháp đặt trong Harness |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **Lặp không tiến bộ** | Gọi một công cụ lặp lại nhiều lần với cùng tham số hoặc biến thể nhỏ, kết quả trả về y hệt. | Hỏi `search_flights("SGN","DAD","07/10")` nhận `{"status":"error","error":"not found"}` lặp lại 10 vòng đến hết ngân sách vì tool báo lỗi quá chung chung. | Trả về mã lỗi chi tiết kèm gợi ý sửa: `{"status": "invalid_param", "param": "date", "hint": "Dùng YYYY-MM-DD, ví dụ 2026-10-07"}`, kết hợp `LoopDetector`. |
| **2** | **Bịa đặt thông tin (Hallucination)** | Xuất hiện số liệu, ngày tháng, mã ID không hề có trong dữ liệu tool trả về. Lỗi ngầm, chương trình chạy trơn tru. | Tool chỉ trả về `VN122` và `QH118`, agent chưa gọi `book_seat` hay `pay` nhưng V2 đã chốt: *"Done! Booked VN999, seat 5C, for 1,200,000 VND."* | **3 lớp chặn:** (1) Chặn gọi tên tool không tồn tại; (2) Validate định dạng tham số trước khi gọi; (3) Đối chiếu chéo toàn bộ số, ID, tên riêng trong câu trả lời cuối với kết quả tool và trạng thái `is_done()`. |
| **3** | **Quên yêu cầu ban đầu** | Log không báo lỗi, nhưng hành động ở vòng cuối không còn thỏa mãn ràng buộc gốc do lịch sử hội thoại quá dài. | Yêu cầu bay **sáng** dưới 2 triệu. Có 2 chuyến: `VN122` (08:10, 1.85tr) và `QH118` (15:40, 1.64tr). Agent chọn đặt `QH118` vì rẻ hơn mà quên mất điều kiện bay sáng. | Lưu yêu cầu thành cấu trúc dữ liệu cố định (`CONSTRAINTS = Constraints(date="2026-10-07", depart_before="12:00", max_price=2_000_000)`) và gọi `CONSTRAINTS.is_ok(flight)` trước khi `book_seat` và trước khi trả lời. |
| **4** | **Tin vào dữ liệu sai** | Log "sạch" (không lặp, không lỗi), nhưng tool trả kết quả mơ hồ khiến agent diễn dịch sai ở bước đầu và kéo theo toàn bộ suy luận sau sai theo. | `search_flights` bị timeout/lỗi dịch vụ nhưng lại trả về rỗng `{}`. Agent kết luận chắc nịch: *"Không có chuyến bay nào từ SGN đi DAD ngày 2026-10-07."* | Ràng buộc mọi tool phải trả về trạng thái tường minh phân biệt rõ các trường hợp: `{"status": "ok", "flights": []}` (hết chuyến thật) vs `{"status": "error", "error": "timeout", "hint": "Dịch vụ lỗi, thử lại sau"}`. |

---

## Phần 05: Bài Tập Về Nhà (BTVN#3)

**Đề bài:** Dựng Agent đặt vé máy bay bằng LangChain / LangGraph. Tạo tool mockup, viết lớp harness hoàn chỉnh và nộp file mã nguồn (`.py`) kèm báo cáo.

### Các yêu cầu bắt buộc:

1. **Cài đặt đầy đủ các lớp của Harness:**
   * Ràng buộc lưu trữ dưới dạng dữ liệu (`Constraints`).
   * Tiêu chí hoàn thành kiểm chứng bằng code (`is_done()`).
   * Kiểm quyền trước khi thực thi hành động rủi ro (Human-in-the-loop).
   * Cơ chế phát hiện lặp/bế tắc và bàn giao cho con người (Handoff).
2. **Triển khai Agent theo 3 mẫu thiết kế:**
   * **ReAct**
   * **Plan-then-Execute**
   * **Mẫu lai (ReAct + Plan)**
3. **Đánh giá thực nghiệm:** So sánh hiệu quả của 3 mẫu thiết kế trên cùng bộ kịch bản kiểm thử (độ chính xác theo ràng buộc, số vòng lặp, chi phí token, khả năng phục hồi khi gặp lỗi tool).