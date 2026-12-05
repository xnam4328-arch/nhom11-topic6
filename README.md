# Topic 6 – Phát hiện & Phân vùng Hành vi Bất thường trong Giám sát

**Sinh viên thực hiện:** Trịnh Xuân Nam — MSSV: `054205000886` (Nhóm 11 — thực hiện 100% nội dung đồ án)

Hệ thống giám sát thông minh kết hợp:
- **Object Detection**: YOLOv8 (`yolov8n.pt` / `yolov8s.pt`) phát hiện người và phương tiện.
- **Multi-Object Tracking + ReID**: BoT-SORT (`with_reid: True` trong `configs/botsort_reid.yaml`) giữ ổn định Track ID qua che khuất.
- **Anomaly Segmentation**: ConvLSTM AutoEncoder (`src/model.py`) tái tạo chuỗi khung hình để phân vùng điểm ảnh bất thường (overlay mask & heatmap), kèm hai mô hình **Baseline** (`Simple2DAutoEncoder` và `Frame-Difference`) để so sánh định lượng.

## 1. Cài đặt môi trường (Windows PowerShell)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. Cấu trúc dữ liệu

Đặt dữ liệu chuẩn **UCSD Ped2** (hoặc **Avenue** / dữ liệu tự thu) theo dạng thư mục khung hình:

```text
data/
├── UCSDped2/
│   ├── Train/
│   │   ├── Train001/ (001.tif, 002.tif, ...)
│   │   └── ...
│   └── Test/
│       ├── Test001/
│       ├── Test001_gt/   # (Tùy chọn: mask ground-truth để tính Pixel AUC & mIoU)
│       └── ...
└── custom_video/
    └── Train/
        └── Video001/
```

## 3. Huấn luyện mô hình

Huấn luyện **ConvLSTM-AE** (mô hình đề xuất — tự chọn `data/UCSDped2/Train` hoặc `data/custom_video/Train`):

```powershell
.\.venv\Scripts\python.exe src/train.py --model convlstm --epochs 30 --save-path weights/convlstm_ae.pth
```

Huấn luyện **2D AutoEncoder** (Baseline không có lớp thời gian ConvLSTM để so sánh):

```powershell
.\.venv\Scripts\python.exe src/train.py --model ae2d --epochs 30 --save-path weights/baseline_ae2d.pth
```

Có thể chỉ định thư mục dữ liệu riêng bằng `--train-dir data/custom_video/Train`.

## 4. Đánh giá & So sánh với Baseline

Chạy đánh giá trên cùng tập Test (`Frame ROC-AUC`, `Frame AP`, `Pixel ROC-AUC`, `Mean IoU`, `FPS`) và xuất bảng `results/evaluation_summary.csv`:

```powershell
.\.venv\Scripts\python.exe src/evaluate.py --test-root data/UCSDped2/Test --methods frame_diff ae2d convlstm
```

## 5. Chạy Demo giao diện Streamlit

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Trên thanh bên (sidebar) bạn có thể:
- Chuyển đổi trực tiếp giữa **ConvLSTM-AE (Đề xuất)**, **2D AutoEncoder (Baseline)** và **Frame-Difference (Baseline cổ điển)**.
- Bật/tắt **ReID Tracking (BoT-SORT)** so với **ByteTrack**.
- Điều chỉnh ngưỡng `Pixel Threshold`, `Box Anomaly Ratio`, `YOLO Conf` và bật/tắt luật cảnh báo phương tiện vào lối đi bộ (`cid != 0`).

## 6. Chạy suy luận qua dòng lệnh (CLI)

```powershell
.\.venv\Scripts\python.exe src/inference_pipeline.py --input path/to/video.mp4 --output results/output_demo.mp4 --model convlstm
```
