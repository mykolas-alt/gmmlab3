from __future__ import annotations

import torch

CONFIG = {
    "checkpoint_path": "./checkpoints/best.pt",
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "image_size": 96,
    "host": "0.0.0.0",
    "port": 8000,
}

