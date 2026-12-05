# Báo cáo Tổng kết Đồ án – Topic 6
**Tên đề tài:** Phát hiện, theo dõi đa đối tượng (ReID) và phân vùng hành vi bất thường trong hệ thống camera giám sát thông minh  
**Học phần:** Xử lý ảnh và Thị giác máy tính (`012012103603`)  
**Nhóm thực hiện:** Nhóm 11  
**Sinh viên thực hiện:** Trịnh Xuân Nam — MSSV: `054205000886` *(Thực hiện 100% khối lượng công việc)*

---

## 1. Vấn đề, Người sử dụng và Phạm vi

- **Người sử dụng:** Nhân viên vận hành phòng giám sát an ninh (tòa nhà, khuôn viên trường học, phố đi bộ, bãi đỗ xe).
- **Vấn đề hiện tại:** Giám sát thủ công nhiều luồng camera dễ mệt mỏi, bỏ sót sự cố bất thường (phương tiện đi vào lối đi bộ, chạy đột ngột, hành vi xâm nhập) và khó truy vết lại đối tượng gây ra sự cố.
- **Mục tiêu đầu ra:**
  1. Phát hiện chính xác người và phương tiện (YOLOv8).
  2. Theo dõi liên tục từng đối tượng kèm mã định danh ổn định qua che khuất (BoT-SORT + ReID).
  3. Phân vùng chính xác khu vực xảy ra chuyển động/hành vi bất thường ở mức điểm ảnh (ConvLSTM AutoEncoder) và liên kết trực tiếp với Track ID để ghi nhật ký cảnh báo.
- **Phạm vi:**
  - *Bắt buộc:* Xử lý video camera cố định (góc quay tĩnh như UCSD Ped2 / Avenue), phát hiện & phân vùng bất thường theo thời gian thực/gần thời gian thực, giao diện demo trực quan.
  - *Mở rộng:* Cho phép so sánh trực tiếp mô hình đề xuất với Baseline trên giao diện web, tùy chỉnh ngưỡng cảnh báo và xuất video kết quả + nhật ký CSV.

---

## 2. Dữ liệu sử dụng

| Tập dữ liệu | Vai trò | Mô tả |
|---|---|---|
| **UCSD Ped2** | Tập chuẩn đánh giá (Train/Test) | Video lối đi bộ (chỉ gồm người đi bộ bình thường ở tập Train; tập Test xuất hiện xe đạp, xe trượt, xe điện, chuyển động lạ). Có nhãn frame-level và pixel-level mask (`TestXXX_gt`). |
| **Avenue Dataset** *(tùy chọn mở rộng)* | Kiểm thử tổng quát hóa | Video sảnh khuôn viên với các hành vi chạy, ném đồ, đi ngược chiều. |
| **Custom Video (`data/custom_video`)** | Dữ liệu mẫu kiểm thử | Video thực tế cắt thành 259 khung hình chuẩn hóa về kích thước `128x128` RGB, chuỗi `seq_len = 8`. |

---

## 3. Phương pháp & Kiến trúc hệ thống

Hệ thống gồm hai nhánh xử lý song song và tầng kết hợp (Fusion):

1. **Nhánh Detection + ReID Tracking:**
   - **YOLOv8n/s** phát hiện 4 lớp mục tiêu (`person`, `bicycle`, `car`, `motorcycle`).
   - **BoT-SORT (`with_reid: True`, `gmc_method: sparseOptFlow`)** kết hợp đặc trưng ngoại hình ReID và bù chuyển động để duy trì Track ID ổn định và vẽ quỹ đạo di chuyển.
2. **Nhánh Anomaly Segmentation (Mô hình đề xuất – `ConvLSTMAutoEncoder`):**
   - Chỉ huấn luyện trên video **bình thường** bằng hàm mất mát tái tạo MSE (`nn.MSELoss`).
   - Kiến trúc: 2 lớp `Conv2d` Encoder → 2 tầng `ConvLSTMCell` học phụ thuộc không-thời gian trên chuỗi 8 khung hình → 2 lớp `ConvTranspose2d` Decoder tái tạo khung hình.
   - Bản đồ sai số tái tạo $E(x, y) = \frac{1}{C}\sum_c (I_t - \hat{I}_t)^2$ được làm mượt bằng Gaussian Blur và ngưỡng hóa (`pixel_thresh`) để tạo mặt nạ phân vùng bất thường.
3. **Tầng Kết hợp Cảnh báo theo Track ID:**
   - Tính tỷ lệ diện tích mặt nạ bất thường nằm trong Bounding Box của từng Track ID (`anomaly_ratio`).
   - Kích hoạt cảnh báo nếu `anomaly_ratio >= box_anomaly_ratio` (và tùy chọn luật `cid != 0` cho khu vực chỉ dành cho người đi bộ).

### Các mô hình Baseline để so sánh
- **Baseline 1 (`Frame-Difference`):** Sai lệch bình phương giữa hai khung hình liên tiếp $|I_t - I_{t-1}|^2$ (không cần huấn luyện).
- **Baseline 2 (`Simple2DAutoEncoder`):** Kiến trúc Encoder–Decoder 2D tương đương nhưng **bỏ hai lớp ConvLSTM** (chỉ học đặc trưng không gian từng khung hình, không học chuỗi thời gian).

---

## 4. Kết quả Đánh giá & So sánh với Baseline

Kết quả đo thực tế trên toàn bộ **12 video Test của UCSD Ped2** (`Test001`–`Test012`, tổng cộng **2.010 khung hình** kèm mặt nạ pixel-level `Test001_gt`–`Test012_gt`, ngưỡng phân vùng `pixel_thresh = 0.015`, chạy trên CPU), lưu tại `results/evaluation_summary.csv`:

| Phương pháp | Vai trò | Frame ROC-AUC (%) | Frame AP (%) | Pixel ROC-AUC (%) | Mean IoU (%) | Tốc độ (FPS) |
|---|---|---:|---:|---:|---:|---:|
| Frame-Difference | Baseline 1 (cổ điển) | **89.85** | **97.25** | **96.85** | **24.36** | 4158.2 |
| Simple 2D AutoEncoder *(10 epochs, UCSD Ped2)* | Baseline 2 (không gian) | 72.70 | 91.04 | 92.41 | 9.25 | 50.7 |
| **ConvLSTM AutoEncoder** *(10 epochs, UCSD Ped2)* | **Mô hình đề xuất (không-thời gian)** | 71.82 | 89.50 | 92.20 | **12.64** | 15.7 |

### Nhận xét từ kết quả thực nghiệm
- **Hiệu quả của huấn luyện đúng miền dữ liệu:** Khi dùng trọng số cũ huấn luyện trên `custom_video`, `ConvLSTM-AE` chỉ đạt `52.53%` Frame AUC và `77.10%` Pixel AUC. Sau khi huấn luyện trên `UCSDped2/Train` (10 epochs, `stride=6`), Frame AUC tăng lên **71.82%** (+19.29%), Pixel AUC đạt **92.20%** (+15.10%) và Mean IoU đạt **12.64%**.
- **So sánh `ConvLSTM-AE` vs `Simple 2D-AE`:** Cả hai đạt Pixel ROC-AUC tương đương (~92.2–92.4%), trong đó `ConvLSTM-AE` cho chất lượng phân vùng **Mean IoU cao hơn (+3.39%)** nhờ học được ngữ cảnh chuyển động theo chuỗi 8 khung hình. Với 10 epochs trên CPU, `ConvLSTM-AE` vẫn còn dư địa cải thiện (Train MSE `0.001476` so với `0.001024` của `2D-AE`) nếu huấn luyện thêm 30–50 epochs trên GPU với `stride=2`.
- **Lý do `Frame-Difference` đạt điểm cao trên UCSD Ped2:** Tập UCSD Ped2 có góc camera hoàn toàn cố định và các bất thường chính (xe đạp, xe điện, ván trượt) di chuyển nhanh hơn hẳn người đi bộ nên sai khác giữa 2 khung hình liên tiếp rất rõ. Tuy nhiên, `Frame-Difference` không học được đặc trưng ngoại hình của cảnh bình thường, dễ nhiễu khi ánh sáng thay đổi hoặc camera rung, và bỏ sót vật thể bất thường đứng yên/di chuyển chậm — đây là lý do hệ thống kết hợp **YOLOv8 + BoT-SORT ReID + AutoEncoder** vẫn cần thiết trong bài toán giám sát thực tế.

---

## 5. Phân tích Lỗi và Giới hạn

1. **Độ nhạy với thay đổi ánh sáng / bóng đổ:** Mô hình AutoEncoder dựa trên MSE có thể tăng sai số tái tạo khi ánh sáng ngoài trời thay đổi đột ngột hoặc camera rung lắc.
2. **Giả định phạm vi góc quay cố định:** Nếu chuyển sang góc camera hoàn toàn mới chưa từng xuất hiện trong tập Train, nền lạ sẽ gây sai số cao → cần fine-tune lại trọng số ConvLSTM-AE trên video bình thường của camera đó.
3. **Báo động giả ở luật phương tiện (`cid != 0`):** Luật này chỉ phù hợp với khu vực cấm xe (như UCSD Ped1/Ped2). Trên giao diện demo đã bổ sung nút bật/tắt để phù hợp cả với video đường phố thông thường.
4. **Độ phân giải đầu vào AutoEncoder (`128x128`):** Giúp đạt tốc độ suy luận nhanh nhưng có thể làm mờ các vật thể bất thường quá nhỏ ở xa camera.

---

## 6. Hướng dẫn Cài đặt & Chạy Demo

Xem chi tiết các lệnh cài đặt, huấn luyện, đánh giá và khởi chạy giao diện Streamlit trong file `README.md`.

---

## 7. Thông tin & Mức độ đóng góp

| Họ và tên | MSSV | Vai trò & Công việc thực hiện | Mức độ đóng góp |
|---|---|---|---:|
| **Trịnh Xuân Nam** | `054205000886` | Thực hiện toàn bộ đồ án: chuẩn bị dữ liệu (UCSD Ped2 & Custom Video), cài đặt & huấn luyện mô hình YOLOv8 + BoT-SORT ReID + ConvLSTM-AE & các Baseline, đánh giá định lượng, xây dựng giao diện Web Demo Streamlit, viết báo cáo & làm slide thuyết trình. | **100%** |
