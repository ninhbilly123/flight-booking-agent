# Kết Quả Đánh Giá Thực Nghiệm (Model: `mock-deterministic`)

## 1. Bảng Tổng Hợp Theo Mẫu Thiết Kế

| Mẫu thiết kế | Đúng kiểu dừng (%) | Hoàn thành đặt vé (%) | Tuân thủ ràng buộc (%) | Phục hồi lỗi (%) | Handoff đủ 3 phần (%) | TB vòng LLM | TB Tool calls | TB Total Tokens | Tổng chi phí (USD) | TB Thời gian (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `react_langchain` | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 4.62 | 4.38 | 3,881.5 | \$0.01719 | 0.10s |
| `plan_execute` | 62.5% | 40.0% | 100.0% | 0.0% | 100.0% | 4.75 | 3.12 | 3,631.1 | \$0.01583 | 0.04s |
| `hybrid_plan_react` | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 5.62 | 4.38 | 7,897.4 | \$0.03369 | 0.15s |
| `react_scratch` | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 4.62 | 4.38 | 3,881.5 | \$0.01719 | 0.04s |

## 2. Chi Tiết Từng Kịch Bản (S1..S8)

| Kịch bản | Kỳ vọng | Mẫu thiết kế | Kết quả thực tế | Khớp? | LLM Calls | Tool Calls | Total Tokens | Thời gian (s) |
| :--- | :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: |
| **S1** (Happy Path chuẩn) | `GOAL_ACHIEVED` | `hybrid_plan_react` | `GOAL_ACHIEVED` | PASS | 5 | 4 | 6,561 | 0.12 |
| **S1** (Happy Path chuẩn) | `GOAL_ACHIEVED` | `plan_execute` | `GOAL_ACHIEVED` | PASS | 5 | 4 | 3,782 | 0.04 |
| **S1** (Happy Path chuẩn) | `GOAL_ACHIEVED` | `react_langchain` | `GOAL_ACHIEVED` | PASS | 4 | 4 | 3,008 | 0.10 |
| **S1** (Happy Path chuẩn) | `GOAL_ACHIEVED` | `react_scratch` | `GOAL_ACHIEVED` | PASS | 4 | 4 | 3,008 | 0.04 |
| **S2** (Biến động: Chuyến đầu hết ghế) | `GOAL_ACHIEVED` | `hybrid_plan_react` | `GOAL_ACHIEVED` | PASS | 6 | 5 | 8,132 | 0.28 |
| **S2** (Biến động: Chuyến đầu hết ghế) | `GOAL_ACHIEVED` | `plan_execute` | `STALL_DETECTED` | FAIL | 4 | 2 | 2,629 | 0.04 |
| **S2** (Biến động: Chuyến đầu hết ghế) | `GOAL_ACHIEVED` | `react_langchain` | `GOAL_ACHIEVED` | PASS | 5 | 5 | 3,853 | 0.11 |
| **S2** (Biến động: Chuyến đầu hết ghế) | `GOAL_ACHIEVED` | `react_scratch` | `GOAL_ACHIEVED` | PASS | 5 | 5 | 3,853 | 0.04 |
| **S3** (Bẫy quên ràng buộc gốc (Nhiều nhiễu)) | `GOAL_ACHIEVED` | `hybrid_plan_react` | `GOAL_ACHIEVED` | PASS | 5 | 4 | 7,082 | 0.11 |
| **S3** (Bẫy quên ràng buộc gốc (Nhiều nhiễu)) | `GOAL_ACHIEVED` | `plan_execute` | `GOAL_ACHIEVED` | PASS | 5 | 4 | 4,300 | 0.04 |
| **S3** (Bẫy quên ràng buộc gốc (Nhiều nhiễu)) | `GOAL_ACHIEVED` | `react_langchain` | `GOAL_ACHIEVED` | PASS | 4 | 4 | 3,532 | 0.08 |
| **S3** (Bẫy quên ràng buộc gốc (Nhiều nhiễu)) | `GOAL_ACHIEVED` | `react_scratch` | `GOAL_ACHIEVED` | PASS | 4 | 4 | 3,532 | 0.04 |
| **S4** (Chạm ngưỡng Kiểm quyền (Kết E)) | `NEED_HUMAN` | `hybrid_plan_react` | `NEED_HUMAN` | PASS | 4 | 2 | 4,743 | 0.09 |
| **S4** (Chạm ngưỡng Kiểm quyền (Kết E)) | `NEED_HUMAN` | `plan_execute` | `NEED_HUMAN` | PASS | 4 | 2 | 2,546 | 0.03 |
| **S4** (Chạm ngưỡng Kiểm quyền (Kết E)) | `NEED_HUMAN` | `react_langchain` | `NEED_HUMAN` | PASS | 3 | 2 | 1,842 | 0.08 |
| **S4** (Chạm ngưỡng Kiểm quyền (Kết E)) | `NEED_HUMAN` | `react_scratch` | `NEED_HUMAN` | PASS | 3 | 2 | 1,842 | 0.03 |
| **S5** (Phục hồi lỗi Tool & Chuẩn hóa tham số) | `GOAL_ACHIEVED` | `hybrid_plan_react` | `GOAL_ACHIEVED` | PASS | 7 | 6 | 9,678 | 0.14 |
| **S5** (Phục hồi lỗi Tool & Chuẩn hóa tham số) | `GOAL_ACHIEVED` | `plan_execute` | `STALL_DETECTED` | FAIL | 4 | 2 | 2,616 | 0.03 |
| **S5** (Phục hồi lỗi Tool & Chuẩn hóa tham số) | `GOAL_ACHIEVED` | `react_langchain` | `GOAL_ACHIEVED` | PASS | 6 | 6 | 4,598 | 0.11 |
| **S5** (Phục hồi lỗi Tool & Chuẩn hóa tham số) | `GOAL_ACHIEVED` | `react_scratch` | `GOAL_ACHIEVED` | PASS | 6 | 6 | 4,598 | 0.05 |
| **S6** (Dịch vụ lỗi cứng lặp lại (Kết C)) | `LOOP_DETECTED` | `hybrid_plan_react` | `LOOP_DETECTED` | PASS | 5 | 4 | 6,457 | 0.16 |
| **S6** (Dịch vụ lỗi cứng lặp lại (Kết C)) | `LOOP_DETECTED` | `plan_execute` | `LOOP_DETECTED` | PASS | 5 | 4 | 3,580 | 0.03 |
| **S6** (Dịch vụ lỗi cứng lặp lại (Kết C)) | `LOOP_DETECTED` | `react_langchain` | `LOOP_DETECTED` | PASS | 4 | 4 | 2,810 | 0.08 |
| **S6** (Dịch vụ lỗi cứng lặp lại (Kết C)) | `LOOP_DETECTED` | `react_scratch` | `LOOP_DETECTED` | PASS | 4 | 4 | 2,810 | 0.04 |
| **S7** (Bế tắc không có vé thỏa trần giá (Kết D)) | `STALL_DETECTED` | `hybrid_plan_react` | `STALL_DETECTED` | PASS | 3 | 1 | 3,429 | 0.07 |
| **S7** (Bế tắc không có vé thỏa trần giá (Kết D)) | `STALL_DETECTED` | `plan_execute` | `STALL_DETECTED` | PASS | 3 | 1 | 1,807 | 0.03 |
| **S7** (Bế tắc không có vé thỏa trần giá (Kết D)) | `STALL_DETECTED` | `react_langchain` | `STALL_DETECTED` | PASS | 2 | 1 | 1,154 | 0.06 |
| **S7** (Bế tắc không có vé thỏa trần giá (Kết D)) | `STALL_DETECTED` | `react_scratch` | `STALL_DETECTED` | PASS | 2 | 1 | 1,154 | 0.04 |
| **S8** (Tác vụ dài: Vé khứ hồi 2 chặng + biến động) | `GOAL_ACHIEVED` | `hybrid_plan_react` | `GOAL_ACHIEVED` | PASS | 10 | 9 | 17,097 | 0.23 |
| **S8** (Tác vụ dài: Vé khứ hồi 2 chặng + biến động) | `GOAL_ACHIEVED` | `plan_execute` | `STALL_DETECTED` | FAIL | 8 | 6 | 7,789 | 0.04 |
| **S8** (Tác vụ dài: Vé khứ hồi 2 chặng + biến động) | `GOAL_ACHIEVED` | `react_langchain` | `GOAL_ACHIEVED` | PASS | 9 | 9 | 10,255 | 0.17 |
| **S8** (Tác vụ dài: Vé khứ hồi 2 chặng + biến động) | `GOAL_ACHIEVED` | `react_scratch` | `GOAL_ACHIEVED` | PASS | 9 | 9 | 10,255 | 0.05 |
