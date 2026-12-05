import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from model import ConvLSTMAutoEncoder, Simple2DAutoEncoder

# Standard UCSD Ped2 frame-level ground truth intervals (1-indexed, inclusive)
UCSD_PED2_GT = {
    "Test001": [(61, 180)],
    "Test002": [(95, 180)],
    "Test003": [(1, 146)],
    "Test004": [(31, 180)],
    "Test005": [(1, 129)],
    "Test006": [(1, 159)],
    "Test007": [(46, 180)],
    "Test008": [(1, 180)],
    "Test009": [(1, 120)],
    "Test010": [(1, 150)],
    "Test011": [(1, 180)],
    "Test012": [(88, 180)],
}


def list_image_files(folder_path: str):
    valid_exts = ("*.tif", "*.jpg", "*.jpeg", "*.png", "*.bmp")
    files = []
    for ext in valid_exts:
        files.extend(glob.glob(os.path.join(folder_path, ext)))
    return sorted(files)


def load_preprocessed_frames(folder_path: str, img_size=(128, 128)):
    frame_paths = list_image_files(folder_path)
    processed = []
    for p in frame_paths:
        img = cv2.imread(p)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, img_size).astype(np.float32) / 255.0
        processed.append(np.transpose(img, (2, 0, 1)))
    return processed


def load_gt_masks(gt_folder: str, img_size=(128, 128)):
    if not os.path.isdir(gt_folder):
        return None
    mask_paths = list_image_files(gt_folder)
    if not mask_paths:
        return None
    masks = []
    for p in mask_paths:
        m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        m = cv2.resize(m, img_size, interpolation=cv2.INTER_NEAREST)
        masks.append((m > 0).astype(np.uint8))
    return masks


@torch.no_grad()
def evaluate_folder(
    method: str,
    model,
    folder_path: str,
    seq_len: int = 8,
    img_size=(128, 128),
    device="cpu",
):
    processed = load_preprocessed_frames(folder_path, img_size=img_size)
    n_frames = len(processed)
    scores = np.zeros(n_frames, dtype=np.float32)
    error_maps = np.zeros((n_frames, img_size[1], img_size[0]), dtype=np.float32)

    t0 = time.perf_counter()
    if method == "frame_diff":
        for i in range(1, n_frames):
            diff = (processed[i] - processed[i - 1]) ** 2
            emap = diff.mean(axis=0)
            error_maps[i] = emap
            scores[i] = float(emap.mean())
    else:
        for i in range(seq_len - 1, n_frames):
            clip = np.stack(processed[i - seq_len + 1 : i + 1], axis=0)
            clip_tensor = torch.from_numpy(clip).unsqueeze(0).to(device)
            recon = model(clip_tensor)
            emap, score = model.compute_anomaly_map(clip_tensor, recon)
            error_maps[i] = emap[0].cpu().numpy()
            scores[i] = float(score.item())
    elapsed = max(time.perf_counter() - t0, 1e-6)

    if scores.max() > scores.min():
        norm_scores = (scores - scores.min()) / (scores.max() - scores.min())
    else:
        norm_scores = scores.copy()

    return norm_scores, error_maps, n_frames, elapsed


def evaluate_method(
    method: str,
    test_root: str,
    gt_dict: dict,
    weights_path: str = None,
    seq_len: int = 8,
    img_size=(128, 128),
    pixel_thresh: float = 0.015,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = None

    if method == "convlstm":
        if not weights_path or not os.path.isfile(weights_path):
            raise FileNotFoundError(f"Thiếu trọng số ConvLSTM-AE tại: {weights_path}")
        model = ConvLSTMAutoEncoder(in_channels=3).to(device)
        model.load_state_dict(torch.load(weights_path, map_location=device))
        model.eval()
    elif method == "ae2d":
        if not weights_path or not os.path.isfile(weights_path):
            raise FileNotFoundError(f"Thiếu trọng số Baseline 2D-AE tại: {weights_path}")
        model = Simple2DAutoEncoder(in_channels=3).to(device)
        model.load_state_dict(torch.load(weights_path, map_location=device))
        model.eval()
    elif method != "frame_diff":
        raise ValueError(f"Phương pháp không hợp lệ: {method}")

    all_preds, all_labels = [], []
    pixel_preds, pixel_labels = [], []
    ious = []
    total_frames = 0
    total_time = 0.0
    evaluated_videos = 0

    for folder_name, anomaly_ranges in sorted(gt_dict.items()):
        folder_path = os.path.join(test_root, folder_name)
        if not os.path.isdir(folder_path):
            continue

        scores, error_maps, n_frames, elapsed = evaluate_folder(
            method=method,
            model=model,
            folder_path=folder_path,
            seq_len=seq_len,
            img_size=img_size,
            device=device,
        )
        if n_frames == 0:
            continue

        evaluated_videos += 1
        total_frames += n_frames
        total_time += elapsed

        labels = np.zeros(n_frames, dtype=np.int32)
        for start, end in anomaly_ranges:
            labels[max(0, start - 1) : min(n_frames, end)] = 1

        all_preds.extend(scores.tolist())
        all_labels.extend(labels.tolist())

        # Optional pixel-level evaluation if <TestXXX_gt> mask folder exists
        gt_masks = load_gt_masks(os.path.join(test_root, f"{folder_name}_gt"), img_size=img_size)
        if gt_masks is not None and len(gt_masks) == n_frames:
            for emap, gmask in zip(error_maps, gt_masks):
                if gmask.sum() == 0:
                    continue
                emap_smooth = cv2.GaussianBlur(emap, (7, 7), 0)
                pixel_preds.append(emap_smooth.ravel())
                pixel_labels.append(gmask.ravel())

                pred_bin = (emap_smooth > pixel_thresh).astype(np.uint8)
                inter = np.logical_and(pred_bin == 1, gmask == 1).sum()
                union = np.logical_or(pred_bin == 1, gmask == 1).sum()
                ious.append(float(inter) / float(union) if union > 0 else 0.0)

    if evaluated_videos == 0:
        raise FileNotFoundError(
            f"Không tìm thấy thư mục video test nào khớp ground truth trong '{test_root}'."
        )

    has_both_classes = len(set(all_labels)) > 1
    frame_auc = roc_auc_score(all_labels, all_preds) * 100.0 if has_both_classes else float("nan")
    frame_ap = (
        average_precision_score(all_labels, all_preds) * 100.0 if has_both_classes else float("nan")
    )

    if pixel_preds:
        px_auc = (
            roc_auc_score(np.concatenate(pixel_labels), np.concatenate(pixel_preds)) * 100.0
        )
        mean_iou = float(np.mean(ious)) * 100.0
    else:
        px_auc = float("nan")
        mean_iou = float("nan")

    fps = total_frames / max(total_time, 1e-6)
    return {
        "Method": method,
        "Videos": evaluated_videos,
        "Frames": total_frames,
        "Frame ROC-AUC (%)": round(frame_auc, 2) if not np.isnan(frame_auc) else None,
        "Frame AP (%)": round(frame_ap, 2) if not np.isnan(frame_ap) else None,
        "Pixel ROC-AUC (%)": round(px_auc, 2) if not np.isnan(px_auc) else None,
        "Mean IoU (%)": round(mean_iou, 2) if not np.isnan(mean_iou) else None,
        "Speed (FPS)": round(fps, 1),
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Đánh giá & so sánh Baseline (Frame-Diff, 2D-AE) với ConvLSTM-AE"
    )
    parser.add_argument(
        "--test-root",
        type=str,
        default="data/UCSDped2/Test",
        help="Thư mục chứa các thư mục con Test001, Test002, ... (và tùy chọn Test001_gt)",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["frame_diff", "ae2d", "convlstm"],
        choices=["frame_diff", "ae2d", "convlstm"],
        help="Danh sách phương pháp cần đánh giá",
    )
    parser.add_argument("--convlstm-weights", type=str, default="weights/convlstm_ae.pth")
    parser.add_argument("--ae2d-weights", type=str, default="weights/baseline_ae2d.pth")
    parser.add_argument("--gt-json", type=str, default=None, help="File JSON chứa ground truth tùy chỉnh")
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--pixel-thresh", type=float, default=0.015)
    parser.add_argument(
        "--output-csv",
        type=str,
        default="results/evaluation_summary.csv",
        help="Đường dẫn lưu bảng so sánh kết quả CSV",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.gt_json:
        with open(args.gt_json, "r", encoding="utf-8") as f:
            gt_dict = json.load(f)
    else:
        gt_dict = UCSD_PED2_GT

    weight_map = {
        "convlstm": args.convlstm_weights,
        "ae2d": args.ae2d_weights,
        "frame_diff": None,
    }

    rows = []
    for m in args.methods:
        try:
            res = evaluate_method(
                method=m,
                test_root=args.test_root,
                gt_dict=gt_dict,
                weights_path=weight_map[m],
                seq_len=args.seq_len,
                img_size=(args.img_size, args.img_size),
                pixel_thresh=args.pixel_thresh,
            )
            rows.append(res)
            print(
                f"[{m.upper():10s}] Frame AUC: {res['Frame ROC-AUC (%)']}% | "
                f"Frame AP: {res['Frame AP (%)']}% | "
                f"Pixel AUC: {res['Pixel ROC-AUC (%)']}% | "
                f"mIoU: {res['Mean IoU (%)']}% | FPS: {res['Speed (FPS)']}"
            )
        except FileNotFoundError as exc:
            print(f"[BỎ QUA {m.upper()}] {exc}")

    if rows:
        df = pd.DataFrame(rows)
        os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)
        df.to_csv(args.output_csv, index=False, encoding="utf-8-sig")
        print("\n=== Bảng tổng hợp kết quả ===")
        print(df.to_string(index=False))
        print(f"\nĐã lưu bảng kết quả tại: {args.output_csv}")


if __name__ == "__main__":
    main()
