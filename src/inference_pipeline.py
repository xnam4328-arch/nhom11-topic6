import argparse
import os
import sys
from collections import deque

import cv2
import numpy as np
import torch
from ultralytics import YOLO

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from model import ConvLSTMAutoEncoder, Simple2DAutoEncoder


class AnomalySurveillanceSystem:
    def __init__(
        self,
        ae_weights="weights/convlstm_ae.pth",
        model_type="convlstm",
        yolo_weights="yolov8n.pt",
        tracker_cfg="configs/botsort_reid.yaml",
        seq_len=8,
        img_size=(128, 128),
        pixel_thresh=0.015,
        box_anomaly_ratio=0.15,
        flag_vehicles=True,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.seq_len = seq_len
        self.img_size = img_size
        self.pixel_thresh = pixel_thresh
        self.box_anomaly_ratio = box_anomaly_ratio
        self.tracker_cfg = tracker_cfg if os.path.exists(tracker_cfg) else "bytetrack.yaml"
        self.model_type = model_type
        self.flag_vehicles = flag_vehicles

        self.detector = YOLO(yolo_weights)

        if model_type == "frame_diff":
            self.ae_model = None
        else:
            self.ae_model = (
                Simple2DAutoEncoder(in_channels=3).to(self.device)
                if model_type == "ae2d"
                else ConvLSTMAutoEncoder(in_channels=3).to(self.device)
            )
            if not os.path.isfile(ae_weights):
                raise FileNotFoundError(f"Không tìm thấy trọng số AutoEncoder: {ae_weights}")
            self.ae_model.load_state_dict(torch.load(ae_weights, map_location=self.device))
            self.ae_model.eval()

        self.frame_buffer = deque(maxlen=seq_len)

    def _preprocess_frame(self, frame_bgr):
        img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, self.img_size)
        img = img.astype(np.float32) / 255.0
        return np.transpose(img, (2, 0, 1))

    @torch.no_grad()
    def _predict_anomaly_mask(self, orig_h, orig_w):
        clip = np.stack(list(self.frame_buffer), axis=0)
        if self.ae_model is not None:
            clip_tensor = torch.from_numpy(clip).unsqueeze(0).to(self.device)
            recon = self.ae_model(clip_tensor)
            error_map, frame_score = self.ae_model.compute_anomaly_map(clip_tensor, recon)
            err_np = error_map[0].cpu().numpy()
            score_val = float(frame_score.item())
        else:
            diff = (clip[-1] - clip[-2]) ** 2
            err_np = diff.mean(axis=0)
            score_val = float(err_np.mean())

        err_resized = cv2.resize(err_np, (orig_w, orig_h))
        err_smooth = cv2.GaussianBlur(err_resized, (11, 11), 0)
        binary_mask = (err_smooth > self.pixel_thresh).astype(np.uint8)
        return err_smooth, binary_mask, score_val

    def process_video(self, input_video, output_video="output_demo.mp4"):
        if not os.path.isfile(input_video):
            raise FileNotFoundError(f"Không tìm thấy video đầu vào: {input_video}")

        cap = cv2.VideoCapture(input_video)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

        os.makedirs(os.path.dirname(output_video) or ".", exist_ok=True)
        writer = cv2.VideoWriter(
            output_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
        )

        min_frames = 2 if self.model_type == "frame_diff" else self.seq_len

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            self.frame_buffer.append(self._preprocess_frame(frame))
            vis_frame = frame.copy()

            results = self.detector.track(
                frame,
                persist=True,
                tracker=self.tracker_cfg,
                classes=[0, 1, 2, 3],
                verbose=False,
            )

            binary_mask = np.zeros((h, w), dtype=np.uint8)
            frame_score = 0.0

            if len(self.frame_buffer) >= min_frames:
                _, binary_mask, frame_score = self._predict_anomaly_mask(h, w)

                if binary_mask.any():
                    red_overlay = np.zeros_like(vis_frame)
                    red_overlay[:, :, 2] = 255
                    mask_bool = binary_mask.astype(bool)
                    vis_frame[mask_bool] = cv2.addWeighted(
                        vis_frame[mask_bool], 0.55, red_overlay[mask_bool], 0.45, 0
                    )

            alert_triggered = False
            if results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
                track_ids = results[0].boxes.id.cpu().numpy().astype(int)
                cls_ids = results[0].boxes.cls.cpu().numpy().astype(int)

                for box, tid, cid in zip(boxes, track_ids, cls_ids):
                    x1, y1, x2, y2 = np.clip(box, [0, 0, 0, 0], [w, h, w, h])
                    roi_mask = binary_mask[y1:y2, x1:x2]
                    anomaly_ratio = float(roi_mask.mean()) if roi_mask.size > 0 else 0.0

                    vehicle_alert = self.flag_vehicles and (cid != 0)
                    is_anomaly = (anomaly_ratio >= self.box_anomaly_ratio) or vehicle_alert

                    color = (0, 0, 255) if is_anomaly else (0, 220, 0)
                    label = f"ID:{tid} {'ANOMALY!' if is_anomaly else 'Normal'}"
                    if is_anomaly:
                        alert_triggered = True

                    cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        vis_frame,
                        label,
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        color,
                        2,
                    )

            status_text = f"Score: {frame_score:.4f} | {'ALERT' if alert_triggered else 'NORMAL'}"
            status_color = (0, 0, 255) if alert_triggered else (0, 255, 0)
            cv2.putText(
                vis_frame,
                status_text,
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                status_color,
                2,
            )

            writer.write(vis_frame)

        cap.release()
        writer.release()
        print(f"Đã xuất video kết quả tại: {output_video}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Chạy pipeline YOLOv8 + BoT-SORT ReID + ConvLSTM-AE trên video"
    )
    parser.add_argument("--input", required=True, help="Đường dẫn video đầu vào")
    parser.add_argument("--output", default="results/output_demo.mp4", help="Đường dẫn video đầu ra")
    parser.add_argument(
        "--model",
        choices=["convlstm", "ae2d", "frame_diff"],
        default="convlstm",
        help="Mô hình phân vùng bất thường",
    )
    parser.add_argument("--ae-weights", default="weights/convlstm_ae.pth")
    parser.add_argument("--yolo-weights", default="yolov8n.pt")
    parser.add_argument("--tracker", default="configs/botsort_reid.yaml")
    parser.add_argument("--pixel-thresh", type=float, default=0.015)
    parser.add_argument("--box-anomaly-ratio", type=float, default=0.15)
    parser.add_argument(
        "--no-flag-vehicles",
        action="store_true",
        help="Tắt luật tự động cảnh báo phương tiện (cid != 0)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    system = AnomalySurveillanceSystem(
        ae_weights=args.ae_weights,
        model_type=args.model,
        yolo_weights=args.yolo_weights,
        tracker_cfg=args.tracker,
        pixel_thresh=args.pixel_thresh,
        box_anomaly_ratio=args.box_anomaly_ratio,
        flag_vehicles=not args.no_flag_vehicles,
    )
    system.process_video(args.input, args.output)
