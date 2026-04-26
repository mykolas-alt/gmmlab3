from __future__ import annotations

from dataclasses import dataclass

import torch
from PIL import UnidentifiedImageError

from colorization.inference import colorize_grayscale_bytes, load_checkpoint
from colorization.model import ColorizationCNN


@dataclass
class ModelContext:
    model: ColorizationCNN
    device: torch.device
    image_size: int


def build_model_context(checkpoint_path: str, device_name: str, image_size: int) -> ModelContext:
    device = torch.device(device_name)
    model = ColorizationCNN().to(device).eval()
    checkpoint = load_checkpoint(model, checkpoint_path, device)
    resolved_size = int(checkpoint.get("image_size", image_size))
    return ModelContext(model=model, device=device, image_size=resolved_size)


def colorize_upload(image_bytes: bytes, context: ModelContext) -> bytes:
    try:
        return colorize_grayscale_bytes(
            model=context.model,
            image_bytes=image_bytes,
            image_size=context.image_size,
            device=context.device,
        )
    except UnidentifiedImageError as exc:
        raise ValueError("Uploaded file is not a valid image.") from exc

