# Kết Quả Đánh Giá Thực Nghiệm (Model: `gpt-6-luna`)

## 1. Bảng Tổng Hợp Theo Mẫu Thiết Kế

| Mẫu thiết kế | Đúng kiểu dừng (%) | Hoàn thành đặt vé (%) | Tuân thủ ràng buộc (%) | Phục hồi lỗi (%) | Handoff đủ 3 phần (%) | TB vòng LLM | TB Tool calls | TB Total Tokens | Tổng chi phí (USD) | TB Thời gian (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `react_langchain` | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 4.50 | 4.25 | 4,979.8 | \$0.02084 | 87.90s |
| `plan_execute` | 50.0% | 40.0% | 100.0% | 0.0% | 100.0% | 4.50 | 2.75 | 4,824.8 | \$0.02501 | 94.35s |
| `hybrid_plan_react` | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 6.25 | 4.25 | 10,771.4 | \$0.04612 | 137.76s |
| `react_scratch` | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 4.50 | 4.25 | 4,974.2 | \$0.02079 | 85.55s |

## 2. Chi Tiết Từng Kịch Bản (S1..S8)

| Kịch bản | Kỳ vọng | Mẫu thiết kế | Kết quả thực tế | Khớp? | LLM Calls | Tool Calls | Total Tokens | Thời gian (s) |
| :--- | :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: |
| **S1** (Happy Path chuẩn) | `GOAL_ACHIEVED` | `hybrid_plan_react` | `GOAL_ACHIEVED` | PASS | 5 | 4 | 7,638 | 172.61 |
| **S1** (Happy Path chuẩn) | `GOAL_ACHIEVED` | `plan_execute` | `GOAL_ACHIEVED` | PASS | 5 | 4 | 5,392 | 67.47 |
| **S1** (Happy Path chuẩn) | `GOAL_ACHIEVED` | `react_langchain` | `GOAL_ACHIEVED` | PASS | 4 | 4 | 4,103 | 70.60 |
| **S1** (Happy Path chuẩn) | `GOAL_ACHIEVED` | `react_scratch` | `GOAL_ACHIEVED` | PASS | 4 | 4 | 4,091 | 140.10 |
| **S2** (Biến động: Chuyến đầu hết ghế) | `GOAL_ACHIEVED` | `hybrid_plan_react` | `GOAL_ACHIEVED` | PASS | 7 | 5 | 12,078 | 185.67 |
| **S2** (Biến động: Chuyến đầu hết ghế) | `GOAL_ACHIEVED` | `plan_execute` | `STALL_DETECTED` | FAIL | 4 | 2 | 3,978 | 94.23 |
| **S2** (Biến động: Chuyến đầu hết ghế) | `GOAL_ACHIEVED` | `react_langchain` | `GOAL_ACHIEVED` | PASS | 5 | 5 | 5,250 | 69.50 |
| **S2** (Biến động: Chuyến đầu hết ghế) | `GOAL_ACHIEVED` | `react_scratch` | `GOAL_ACHIEVED` | PASS | 5 | 5 | 5,231 | 109.65 |
| **S3** (Bẫy quên ràng buộc gốc (Nhiều nhiễu)) | `GOAL_ACHIEVED` | `hybrid_plan_react` | `GOAL_ACHIEVED` | PASS | 5 | 4 | 8,175 | 169.89 |
| **S3** (Bẫy quên ràng buộc gốc (Nhiều nhiễu)) | `GOAL_ACHIEVED` | `plan_execute` | `GOAL_ACHIEVED` | PASS | 5 | 4 | 5,855 | 80.34 |
| **S3** (Bẫy quên ràng buộc gốc (Nhiều nhiễu)) | `GOAL_ACHIEVED` | `react_langchain` | `GOAL_ACHIEVED` | PASS | 4 | 4 | 4,652 | 80.11 |
| **S3** (Bẫy quên ràng buộc gốc (Nhiều nhiễu)) | `GOAL_ACHIEVED` | `react_scratch` | `GOAL_ACHIEVED` | PASS | 4 | 4 | 4,633 | 101.00 |
| **S4** (Chạm ngưỡng Kiểm quyền (Kết E)) | `NEED_HUMAN` | `hybrid_plan_react` | `NEED_HUMAN` | PASS | 4 | 2 | 5,605 | 140.78 |
| **S4** (Chạm ngưỡng Kiểm quyền (Kết E)) | `NEED_HUMAN` | `plan_execute` | `NEED_HUMAN` | PASS | 4 | 2 | 3,793 | 96.95 |
| **S4** (Chạm ngưỡng Kiểm quyền (Kết E)) | `NEED_HUMAN` | `react_langchain` | `NEED_HUMAN` | PASS | 3 | 2 | 2,631 | 71.07 |
| **S4** (Chạm ngưỡng Kiểm quyền (Kết E)) | `NEED_HUMAN` | `react_scratch` | `NEED_HUMAN` | PASS | 3 | 2 | 2,641 | 22.70 |
| **S5** (Phục hồi lỗi Tool & Chuẩn hóa tham số) | `GOAL_ACHIEVED` | `hybrid_plan_react` | `GOAL_ACHIEVED` | PASS | 7 | 5 | 11,563 | 76.34 |
| **S5** (Phục hồi lỗi Tool & Chuẩn hóa tham số) | `GOAL_ACHIEVED` | `plan_execute` | `STALL_DETECTED` | FAIL | 4 | 2 | 3,922 | 82.10 |
| **S5** (Phục hồi lỗi Tool & Chuẩn hóa tham số) | `GOAL_ACHIEVED` | `react_langchain` | `GOAL_ACHIEVED` | PASS | 5 | 5 | 5,127 | 79.29 |
| **S5** (Phục hồi lỗi Tool & Chuẩn hóa tham số) | `GOAL_ACHIEVED` | `react_scratch` | `GOAL_ACHIEVED` | PASS | 5 | 5 | 5,095 | 98.48 |
| **S6** (Dịch vụ lỗi cứng lặp lại (Kết C)) | `LOOP_DETECTED` | `hybrid_plan_react` | `LOOP_DETECTED` | PASS | 7 | 4 | 12,163 | 87.25 |
| **S6** (Dịch vụ lỗi cứng lặp lại (Kết C)) | `LOOP_DETECTED` | `plan_execute` | `STALL_DETECTED` | FAIL | 4 | 2 | 3,940 | 99.58 |
| **S6** (Dịch vụ lỗi cứng lặp lại (Kết C)) | `LOOP_DETECTED` | `react_langchain` | `LOOP_DETECTED` | PASS | 4 | 4 | 3,906 | 82.56 |
| **S6** (Dịch vụ lỗi cứng lặp lại (Kết C)) | `LOOP_DETECTED` | `react_scratch` | `LOOP_DETECTED` | PASS | 4 | 4 | 3,900 | 80.94 |
| **S7** (Bế tắc không có vé thỏa trần giá (Kết D)) | `STALL_DETECTED` | `hybrid_plan_react` | `STALL_DETECTED` | PASS | 4 | 1 | 6,073 | 42.65 |
| **S7** (Bế tắc không có vé thỏa trần giá (Kết D)) | `STALL_DETECTED` | `plan_execute` | `STALL_DETECTED` | PASS | 3 | 1 | 2,755 | 93.45 |
| **S7** (Bế tắc không có vé thỏa trần giá (Kết D)) | `STALL_DETECTED` | `react_langchain` | `STALL_DETECTED` | PASS | 2 | 1 | 1,757 | 69.00 |
| **S7** (Bế tắc không có vé thỏa trần giá (Kết D)) | `STALL_DETECTED` | `react_scratch` | `STALL_DETECTED` | PASS | 2 | 1 | 1,742 | 55.16 |
| **S8** (Tác vụ dài: Vé khứ hồi 2 chặng + biến động) | `GOAL_ACHIEVED` | `hybrid_plan_react` | `GOAL_ACHIEVED` | PASS | 11 | 9 | 22,876 | 226.86 |
| **S8** (Tác vụ dài: Vé khứ hồi 2 chặng + biến động) | `GOAL_ACHIEVED` | `plan_execute` | `STALL_DETECTED` | FAIL | 7 | 5 | 8,963 | 140.64 |
| **S8** (Tác vụ dài: Vé khứ hồi 2 chặng + biến động) | `GOAL_ACHIEVED` | `react_langchain` | `GOAL_ACHIEVED` | PASS | 9 | 9 | 12,412 | 181.10 |
| **S8** (Tác vụ dài: Vé khứ hồi 2 chặng + biến động) | `GOAL_ACHIEVED` | `react_scratch` | `GOAL_ACHIEVED` | PASS | 9 | 9 | 12,461 | 76.39 |
