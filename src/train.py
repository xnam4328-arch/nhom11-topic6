import argparse
import os
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from dataset import VideoSequenceDataset
from model import ConvLSTMAutoEncoder, Simple2DAutoEncoder


def resolve_default_train_dir() -> str:
    candidates = [
        "data/UCSDped2/Train",
        "data/custom_video/Train",
    ]
    for path in candidates:
        if os.path.isdir(path):
            return path
    return candidates[0]


def build_model(model_type: str, device: torch.device) -> nn.Module:
    if model_type == "convlstm":
        return ConvLSTMAutoEncoder(in_channels=3).to(device)
    if model_type == "ae2d":
        return Simple2DAutoEncoder(in_channels=3).to(device)
    raise ValueError(f"Không hỗ trợ model_type='{model_type}'. Chọn 'convlstm' hoặc 'ae2d'.")


def train(
    train_dir=None,
    save_path=None,
    model_type="convlstm",
    epochs=30,
    batch_size=8,
    lr=1e-3,
    seq_len=8,
    stride=2,
    img_size=(128, 128),
    num_workers=0,
):
    train_dir = train_dir or resolve_default_train_dir()
    if save_path is None:
        save_path = (
            "weights/convlstm_ae.pth"
            if model_type == "convlstm"
            else "weights/baseline_ae2d.pth"
        )

    if not os.path.isdir(train_dir):
        raise FileNotFoundError(
            f"Không tìm thấy thư mục dữ liệu huấn luyện: '{train_dir}'. "
            "Hãy đặt các thư mục video (chứa khung hình .tif/.jpg/.png) vào đây "
            "hoặc truyền --train-dir <đường dẫn>."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    dataset = VideoSequenceDataset(
        root_dir=train_dir, seq_len=seq_len, stride=stride, img_size=img_size
    )
    if len(dataset) == 0:
        raise ValueError(
            f"Không tìm thấy chuỗi khung hình hợp lệ nào trong '{train_dir}' "
            f"(cần ít nhất {seq_len} khung hình trong mỗi thư mục con)."
        )

    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )

    model = build_model(model_type, device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_loss = float("inf")
    print(
        f"Bắt đầu huấn luyện [{model_type.upper()}] trên {device} | "
        f"Dữ liệu: {train_dir} ({len(dataset)} clips) | Epochs: {epochs}"
    )

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        pbar = tqdm(loader, desc=f"Epoch {epoch}/{epochs}")
        for clips in pbar:
            clips = clips.to(device)
            reconstructed = model(clips)
            loss = criterion(reconstructed, clips)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * clips.size(0)
            pbar.set_postfix(mse=f"{loss.item():.5f}")

        scheduler.step()
        epoch_loss = running_loss / len(dataset)
        print(f"Epoch {epoch:02d} | Train MSE Loss: {epoch_loss:.6f}")

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(model.state_dict(), save_path)
            print(f"  -> Saved best checkpoint at {save_path}")

    return best_loss


def parse_args():
    parser = argparse.ArgumentParser(
        description="Huấn luyện ConvLSTM-AE hoặc Baseline 2D-AE cho phát hiện bất thường"
    )
    parser.add_argument(
        "--model",
        choices=["convlstm", "ae2d"],
        default="convlstm",
        help="Kiến trúc mô hình: 'convlstm' (đề xuất) hoặc 'ae2d' (baseline)",
    )
    parser.add_argument(
        "--train-dir",
        type=str,
        default=None,
        help="Thư mục dữ liệu Train (mặc định tự chọn data/UCSDped2/Train hoặc data/custom_video/Train)",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default=None,
        help="Đường dẫn lưu file trọng số .pth",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        train_dir=args.train_dir,
        save_path=args.save_path,
        model_type=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seq_len=args.seq_len,
        stride=args.stride,
        img_size=(args.img_size, args.img_size),
        num_workers=args.num_workers,
    )
