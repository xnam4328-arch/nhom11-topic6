import os
import tempfile
from collections import defaultdict, deque

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from ultralytics import YOLO

from src.model import ConvLSTMAutoEncoder, Simple2DAutoEncoder

st.set_page_config(
    page_title="Topic 6 - Giám sát & Phân vùng Bất thường",
    page_icon="🛡️",
    layout="wide",
)

COCO_CLASSES = {
    0: "Người (Person)",
    1: "Xe đạp (Bicycle)",
    2: "Ô tô (Car)",
    3: "Xe máy (Motorcycle)",
}

ANOMALY_METHODS = {
    "ConvLSTM-AE (Đề xuất)": "convlstm",
    "2D AutoEncoder (Baseline)": "ae2d",
    "Frame-Difference (Baseline cổ điển)": "frame_diff",
}


@st.cache_resource
def load_models(yolo_name: str, method_key: str, ae_weights_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = YOLO(yolo_name)

    if method_key == "frame_diff":
        return detector, None, device, True

    if method_key == "ae2d":
        ae_model = Simple2DAutoEncoder(in_channels=3).to(device)
    else:
        ae_model = ConvLSTMAutoEncoder(in_channels=3).to(device)

    has_weights = (
        os.path.isfile(ae_weights_path) and os.path.getsize(ae_weights_path) > 0
    )
    if has_weights:
        ae_model.load_state_dict(torch.load(ae_weights_path, map_location=device))
        ae_model.eval()

    return detector, ae_model, device, has_weights


def preprocess_frame(frame_bgr: np.ndarray, img_size=(128, 128)) -> np.ndarray:
    img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, img_size)
    img = img.astype(np.float32) / 255.0
    return np.transpose(img, (2, 0, 1))


@torch.no_grad()
def compute_segmentation_mask(
    frame_buffer: deque,
    ae_model,
    device: torch.device,
    has_weights: bool,
    method_key: str,
    orig_h: int,
    orig_w: int,
    pixel_thresh: float,
):
    clip = np.stack(list(frame_buffer), axis=0)

    if method_key != "frame_diff" and ae_model is not None and has_weights:
        clip_tensor = torch.from_numpy(clip).unsqueeze(0).to(device)
        recon = ae_model(clip_tensor)
        error_map, frame_score = ae_model.compute_anomaly_map(clip_tensor, recon)
        err_np = error_map[0].cpu().numpy()
        score_val = float(frame_score.item())
    else:
        diff = (clip[-1] - clip[-2]) ** 2
        err_np = diff.mean(axis=0)
        score_val = float(err_np.mean())

    err_resized = cv2.resize(err_np, (orig_w, orig_h))
    err_smooth = cv2.GaussianBlur(err_resized, (11, 11), 0)
    binary_mask = (err_smooth > pixel_thresh).astype(np.uint8)
    return err_smooth, binary_mask, score_val


def render_heatmap(err_smooth: np.ndarray, pixel_thresh: float) -> np.ndarray:
    norm_val = np.clip(err_smooth / max(pixel_thresh * 2.5, 1e-5), 0.0, 1.0)
    heatmap_bgr = cv2.applyColorMap((norm_val * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)


def main():
    st.title("🛡️ Hệ thống Phát hiện & Phân vùng Hành vi Bất thường (Topic 6)")
    st.caption(
        "Kiến trúc kết hợp: YOLOv8 + BoT-SORT (ReID Tracking) & ConvLSTM AutoEncoder (Anomaly Segmentation)"
    )

    with st.sidebar:
        st.header("⚙️ Cấu hình Mô hình")
        yolo_choice = st.selectbox(
            "Mô hình Detection (YOLOv8)",
            options=["yolov8n.pt", "yolov8s.pt"],
            index=0,
        )
        use_reid = st.toggle("Bật ReID Tracking (BoT-SORT)", value=True)
        tracker_cfg = (
            "configs/botsort_reid.yaml"
            if (use_reid and os.path.exists("configs/botsort_reid.yaml"))
            else "bytetrack.yaml"
        )

        method_label = st.selectbox(
            "Mô hình Phân vùng Bất thường",
            options=list(ANOMALY_METHODS.keys()),
            index=0,
        )
        method_key = ANOMALY_METHODS[method_label]
        default_weight = (
            "weights/convlstm_ae.pth"
            if method_key == "convlstm"
            else "weights/baseline_ae2d.pth"
        )
        ae_weights_path = st.text_input(
            "Đường dẫn trọng số AutoEncoder",
            value=default_weight,
            disabled=(method_key == "frame_diff"),
        )

        st.divider()
        st.header("🎚️ Điều chỉnh Ngưỡng & Luật Cảnh báo")
        pixel_thresh = st.slider(
            "Ngưỡng sai số điểm ảnh (Pixel Threshold)",
            min_value=0.001,
            max_value=0.100,
            value=0.015,
            step=0.001,
            format="%.3f",
            help="Giảm ngưỡng để nhạy hơn với chuyển động lạ; tăng ngưỡng để giảm báo động giả.",
        )
        box_anomaly_ratio = st.slider(
            "Tỷ lệ vùng bất thường trong BBox",
            min_value=0.05,
            max_value=0.80,
            value=0.15,
            step=0.05,
            help="Tỷ lệ diện tích mặt nạ bất thường đè lên người/vật thể để kích hoạt cảnh báo ID.",
        )
        conf_thresh = st.slider(
            "Ngưỡng tin cậy phát hiện (YOLO Conf)",
            min_value=0.15,
            max_value=0.85,
            value=0.40,
            step=0.05,
        )
        flag_vehicles = st.toggle(
            "Cảnh báo phương tiện vào lối đi bộ (UCSD Ped)",
            value=True,
            help="Bật khi giám sát khu vực chỉ dành cho người đi bộ (xe đạp/xe máy/ô tô bị xem là bất thường). Tắt nếu test video đường phố thông thường.",
        )

        st.divider()
        st.header("🎨 Tùy chọn Hiển thị")
        show_seg_mask = st.checkbox("Hiển thị vùng phân vùng đỏ (Segmentation)", value=True)
        show_trails = st.checkbox("Vẽ quỹ đạo di chuyển (Track Trails)", value=True)
        show_heatmap_panel = st.checkbox("Hiển thị khung Heatmap sai số", value=True)

    detector, ae_model, device, has_weights = load_models(
        yolo_choice, method_key, ae_weights_path
    )
    if method_key != "frame_diff" and not has_weights:
        st.warning(
            f"Tệp trọng số `{ae_weights_path}` chưa tồn tại hoặc đang rỗng. Hệ thống đang tạm fallback sang **Frame-Difference** để kiểm thử giao diện. Hãy chạy `python src/train.py --model {method_key}` để huấn luyện mô hình."
        )

    uploaded_file = st.file_uploader(
        "📂 Tải video giám sát lên (MP4, AVI, MOV, MKV)",
        type=["mp4", "avi", "mov", "mkv"],
    )

    if uploaded_file is None:
        st.info(
            "Vui lòng tải lên một đoạn video giám sát (từ tập UCSD Ped2, Avenue hoặc video thực tế) để bắt đầu."
        )
        return

    file_ext = os.path.splitext(uploaded_file.name)[1] or ".mp4"
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=file_ext)
    tfile.write(uploaded_file.read())
    tfile.close()
    input_video_path = tfile.name

    col_btn1, col_btn2 = st.columns([1, 4])
    with col_btn1:
        start_btn = st.button("▶️ Bắt đầu Phân tích", type="primary", use_container_width=True)
    with col_btn2:
        st.markdown(
            f"**Tệp đã chọn:** `{uploaded_file.name}` | **Mô hình:** `{method_label}` | **Thiết bị:** `{str(device).upper()}`"
        )

    if not start_btn:
        st.video(input_video_path)
        return

    cap = cv2.VideoCapture(input_video_path)
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

    output_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
    writer = cv2.VideoWriter(
        output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (orig_w, orig_h)
    )

    seq_len = 8
    frame_buffer = deque(maxlen=seq_len)
    track_history = defaultdict(lambda: deque(maxlen=25))
    score_history = []
    alert_logs = []

    progress_bar = st.progress(0, text="Đang khởi tạo bộ theo dõi ReID và mô hình phân vùng...")
    kpi_cols = st.columns(4)
    kpi_frame = kpi_cols[0].empty()
    kpi_tracks = kpi_cols[1].empty()
    kpi_score = kpi_cols[2].empty()
    kpi_status = kpi_cols[3].empty()

    if show_heatmap_panel:
        vis_col1, vis_col2 = st.columns(2)
        with vis_col1:
            st.subheader("🎥 Tracking ReID & Phân vùng Bất thường")
            frame_placeholder = st.empty()
        with vis_col2:
            st.subheader("🔥 Bản đồ nhiệt Sai số (Error Heatmap)")
            heatmap_placeholder = st.empty()
    else:
        st.subheader("🎥 Tracking ReID & Phân vùng Bất thường")
        frame_placeholder = st.empty()
        heatmap_placeholder = None

    st.subheader("📈 Biểu đồ Điểm Bất thường theo Khung hình")
    chart_placeholder = st.empty()

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        frame_buffer.append(preprocess_frame(frame, img_size=(128, 128)))
        vis_frame = frame.copy()

        results = detector.track(
            frame,
            persist=True,
            tracker=tracker_cfg,
            conf=conf_thresh,
            classes=[0, 1, 2, 3],
            verbose=False,
        )

        binary_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
        err_smooth = np.zeros((orig_h, orig_w), dtype=np.float32)
        frame_score = 0.0

        min_frames = 2 if method_key == "frame_diff" else seq_len
        if len(frame_buffer) >= min_frames:
            err_smooth, binary_mask, frame_score = compute_segmentation_mask(
                frame_buffer,
                ae_model,
                device,
                has_weights,
                method_key,
                orig_h,
                orig_w,
                pixel_thresh,
            )

            if show_seg_mask and binary_mask.any():
                red_overlay = np.zeros_like(vis_frame)
                red_overlay[:, :, 2] = 255
                mask_bool = binary_mask.astype(bool)
                vis_frame[mask_bool] = cv2.addWeighted(
                    vis_frame[mask_bool], 0.55, red_overlay[mask_bool], 0.45, 0
                )

        active_ids = 0
        frame_has_alert = False

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            cls_ids = results[0].boxes.cls.cpu().numpy().astype(int)
            active_ids = len(track_ids)

            for box, tid, cid in zip(boxes, track_ids, cls_ids):
                x1, y1, x2, y2 = np.clip(box, [0, 0, 0, 0], [orig_w, orig_h, orig_w, orig_h])
                roi_mask = binary_mask[y1:y2, x1:x2]
                anomaly_ratio = float(roi_mask.mean()) if roi_mask.size > 0 else 0.0

                vehicle_alert = flag_vehicles and (cid != 0)
                is_anomaly = (anomaly_ratio >= box_anomaly_ratio) or vehicle_alert
                color = (0, 0, 255) if is_anomaly else (0, 220, 0)

                if is_anomaly:
                    frame_has_alert = True
                    reason = (
                        "Phương tiện + Sai số vùng"
                        if (vehicle_alert and anomaly_ratio >= box_anomaly_ratio)
                        else ("Phương tiện vào lối đi bộ" if vehicle_alert else "Chuyển động/hành vi bất thường")
                    )
                    alert_logs.append(
                        {
                            "Frame": frame_idx,
                            "Thời điểm (s)": round(frame_idx / fps, 2),
                            "Track ID": int(tid),
                            "Đối tượng": COCO_CLASSES.get(int(cid), f"Class {cid}"),
                            "Lý do": reason,
                            "Tỷ lệ vùng bất thường (%)": round(anomaly_ratio * 100, 1),
                            "Frame Score": round(frame_score, 5),
                        }
                    )

                status_tag = "ANOMALY!" if is_anomaly else "Normal"
                label = f"ID:{tid} | {status_tag} ({anomaly_ratio*100:.0f}%)"
                cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    vis_frame,
                    label,
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    color,
                    2,
                )

                if show_trails:
                    cx, cy = (x1 + x2) // 2, y2
                    track_history[tid].append((cx, cy))
                    pts = np.array(track_history[tid], dtype=np.int32).reshape((-1, 1, 2))
                    if len(pts) > 1:
                        cv2.polylines(vis_frame, [pts], isClosed=False, color=color, thickness=2)

        writer.write(vis_frame)
        score_history.append(frame_score)

        if frame_idx % 2 == 0 or frame_idx == total_frames:
            vis_rgb = cv2.cvtColor(vis_frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(vis_rgb, channels="RGB", use_container_width=True)

            if heatmap_placeholder is not None:
                heatmap_rgb = render_heatmap(err_smooth, pixel_thresh)
                heatmap_placeholder.image(heatmap_rgb, channels="RGB", use_container_width=True)

            kpi_frame.metric("Khung hình", f"{frame_idx} / {total_frames}")
            kpi_tracks.metric("Đối tượng đang theo dõi", f"{active_ids} ID")
            kpi_score.metric("Điểm bất thường", f"{frame_score:.4f}")
            kpi_status.metric(
                "Trạng thái giám sát",
                "🚨 CẢNH BÁO" if frame_has_alert else "✅ BÌNH THƯỜNG",
            )
            progress_bar.progress(
                min(frame_idx / total_frames, 1.0),
                text=f"Đang xử lý khung hình {frame_idx}/{total_frames}...",
            )

    cap.release()
    writer.release()
    progress_bar.empty()
    st.success("Hoàn tất phân tích video!")

    chart_df = pd.DataFrame({"Frame Anomaly Score": score_history})
    chart_placeholder.line_chart(chart_df)

    st.subheader("📋 Nhật ký Cảnh báo Bất thường theo Track ID")
    if alert_logs:
        logs_df = pd.DataFrame(alert_logs)
        st.dataframe(logs_df, use_container_width=True, height=260)
    else:
        st.info("Không ghi nhận hành vi bất thường nào vượt ngưỡng đã chọn.")

    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        with open(output_path, "rb") as f:
            st.download_button(
                label="⬇️ Tải Video Kết quả (MP4)",
                data=f.read(),
                file_name=f"result_{uploaded_file.name}",
                mime="video/mp4",
                use_container_width=True,
            )
    with dl_col2:
        if alert_logs:
            csv_data = pd.DataFrame(alert_logs).to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="⬇️ Tải Nhật ký Cảnh báo (CSV)",
                data=csv_data,
                file_name="anomaly_alert_logs.csv",
                mime="text/csv",
                use_container_width=True,
            )


if __name__ == "__main__":
    main()
