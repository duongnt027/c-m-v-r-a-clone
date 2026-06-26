"""
CMVRA Dataset Loaders
Supports NTU RGB+D (RGB, IR, Depth, Skeleton) and DAA (multi-camera) datasets.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
import cv2
from pathlib import Path
from typing import List, Tuple, Optional, Dict


def load_video_frames(video_path: str, num_frames: int = 8) -> Optional[np.ndarray]:
    """
    Load `num_frames` uniformly-sampled frames from a video file.
    Returns array of shape (T, H, W, C) in RGB, or None if unreadable.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 1:
        cap.release()
        return None
    indices = np.linspace(0, total - 1, num_frames, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
    cap.release()
    if len(frames) == 0:
        return None
    # Pad if needed
    while len(frames) < num_frames:
        frames.append(frames[-1])
    return np.stack(frames[:num_frames])  # (T, H, W, 3)


def load_skeleton_npy(path: str, num_joints: int = 25, max_bodies: int = 2) -> np.ndarray:
    """
    Load NTU skeleton .npy file.
    Expected shape after load: (C, T, V, M) where C=3, V=25, M=2.
    Returns zero array on failure.
    """
    try:
        data = np.load(path)
        # Normalise to expected shape
        if data.ndim == 3:  # (T, V, C) → (C, T, V, 1)
            data = data.transpose(2, 0, 1)[..., np.newaxis]
        elif data.ndim == 4 and data.shape[0] != 3:
            # (T, M, V, C) → (C, T, V, M)
            data = data.transpose(3, 0, 2, 1)
        return data.astype(np.float32)
    except Exception:
        return np.zeros((3, 64, num_joints, max_bodies), dtype=np.float32)


# ---------------------------------------------------------------------------
# NTU RGB+D Dataset
# ---------------------------------------------------------------------------

class NTUDataset(Dataset):
    """
    Multi-modal NTU RGB+D dataset.
    Modalities: rgb, ir, depth, skeleton.
    """

    MODALITY_SUBDIR = {
        "rgb":      "nturgb+d_rgb",
        "ir":       "nturgb+d_ir",
        "depth":    "nturgb+d_depth_masked",
        "skeleton": "nturgb+d_skeletons_npy",
    }

    def __init__(
        self,
        root: str,
        split_file: str,          # .txt with lines: "clip_id label"
        modalities: List[str],    # subset of MODALITY_SUBDIR keys
        num_frames: int = 8,
        img_size: int = 224,
        split: str = "train",
        transform=None,
    ):
        self.root = root
        self.modalities = modalities
        self.num_frames = num_frames
        self.img_size = img_size
        self.transform = transform

        self.samples: List[Tuple[str, int]] = []
        with open(split_file) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    self.samples.append((parts[0], int(parts[1])))

    def _resize_frames(self, frames: np.ndarray) -> np.ndarray:
        """Resize (T, H, W, C) to (T, img_size, img_size, C)."""
        resized = []
        for frame in frames:
            resized.append(cv2.resize(frame, (self.img_size, self.img_size)))
        return np.stack(resized)

    def _frames_to_tensor(self, frames: np.ndarray) -> torch.Tensor:
        """(T, H, W, C) uint8 → (C, T, H, W) float32 in [0,1]."""
        frames = self._resize_frames(frames)
        t = torch.from_numpy(frames).permute(3, 0, 1, 2).float() / 255.0
        # Normalize with ImageNet stats
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1, 1)
        return (t - mean) / std

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        clip_id, label = self.samples[idx]
        out: Dict[str, torch.Tensor] = {}

        for mod in self.modalities:
            if mod == "skeleton":
                path = os.path.join(self.root, self.MODALITY_SUBDIR[mod], clip_id + ".npy")
                data = load_skeleton_npy(path)
                out[mod] = torch.from_numpy(data)
            else:
                ext = ".avi"
                subdir = self.MODALITY_SUBDIR[mod]
                path = os.path.join(self.root, subdir, clip_id + ext)
                frames = load_video_frames(path, self.num_frames)
                if frames is None:
                    # Return zero tensor on failure
                    c = 1 if mod == "depth" else 3
                    out[mod] = torch.zeros(c, self.num_frames, self.img_size, self.img_size)
                else:
                    if mod == "ir":
                        # IR is grayscale; duplicate to 3 channels
                        if frames.shape[-1] == 1:
                            frames = np.repeat(frames, 3, axis=-1)
                    elif mod == "depth":
                        if frames.shape[-1] == 3:
                            frames = frames[:, :, :, :1]   # keep single channel
                        if frames.shape[-1] == 1:
                            frames = np.repeat(frames, 3, axis=-1)
                    out[mod] = self._frames_to_tensor(frames)

        if self.transform:
            out = {k: self.transform(v) for k, v in out.items()}

        return out, label


# ---------------------------------------------------------------------------
# DAA Dataset  (Driver Action Analysis)
# ---------------------------------------------------------------------------

DAA_CAMERAS = [
    "kinect_color", "kinect_ir", "kinect_depth_mp4",
    "ceiling", "inner_mirror", "a_column_co_driver",
    "a_column_driver", "steering_wheel",
]

class DAADataset(Dataset):
    """
    Multi-modal/multi-camera DAA dataset.
    modalities: list of camera names from DAA_CAMERAS.
    """

    def __init__(
        self,
        root: str,
        split_file: str,
        modalities: List[str],
        num_frames: int = 8,
        img_size: int = 224,
        has_skeleton: bool = False,
    ):
        self.root = root
        self.modalities = modalities
        self.num_frames = num_frames
        self.img_size = img_size
        self.has_skeleton = has_skeleton

        self.samples: List[Tuple[str, int]] = []
        with open(split_file) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    self.samples.append((parts[0], int(parts[1])))

    def _load_and_process(self, video_path: str) -> torch.Tensor:
        frames = load_video_frames(video_path, self.num_frames)
        if frames is None:
            return torch.zeros(3, self.num_frames, self.img_size, self.img_size)
        resized = np.stack([cv2.resize(f, (self.img_size, self.img_size)) for f in frames])
        t = torch.from_numpy(resized).permute(3, 0, 1, 2).float() / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1, 1)
        return (t - mean) / std

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        clip_id, label = self.samples[idx]
        out: Dict[str, torch.Tensor] = {}

        for mod in self.modalities:
            if mod == "skeleton":
                path = os.path.join(self.root, "openpose_3d", "clips", clip_id + ".npy")
                data = load_skeleton_npy(path)
                out[mod] = torch.from_numpy(data)
            else:
                # Try to infer split from clip_id
                for split in ("train", "test", "val"):
                    path = os.path.join(self.root, mod, "clips", split, clip_id + ".mp4")
                    if os.path.exists(path):
                        break
                    path = os.path.join(self.root, mod, "clips", split, clip_id + ".avi")
                    if os.path.exists(path):
                        break
                out[mod] = self._load_and_process(path)

        return out, label
