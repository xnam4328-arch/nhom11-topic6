import glob
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class VideoSequenceDataset(Dataset):
    def __init__(self, root_dir, seq_len=8, stride=2, img_size=(128, 128)):
        self.seq_len = seq_len
        self.img_size = img_size
        self.sequences = []

        video_folders = sorted(
            [
                os.path.join(root_dir, d)
                for d in os.listdir(root_dir)
                if os.path.isdir(os.path.join(root_dir, d))
            ]
        )

        valid_exts = ("*.tif", "*.jpg", "*.jpeg", "*.png", "*.bmp")
        for folder in video_folders:
            frames = []
            for ext in valid_exts:
                frames.extend(glob.glob(os.path.join(folder, ext)))
            frames = sorted(frames)

            for i in range(0, len(frames) - seq_len + 1, stride):
                self.sequences.append(frames[i : i + seq_len])

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        frame_paths = self.sequences[idx]
        clip = []
        for path in frame_paths:
            img = cv2.imread(path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, self.img_size)
            img = img.astype(np.float32) / 255.0
            clip.append(img)

        clip = np.stack(clip, axis=0)
        clip = np.transpose(clip, (0, 3, 1, 2))
        return torch.from_numpy(clip)