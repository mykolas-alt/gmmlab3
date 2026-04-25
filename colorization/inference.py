from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.color import lab2rgb
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import resize, to_tensor

from .data import denormalize_ab, denormalize_l, normalize_l
from .model import ColorizationCNN


def load_checkpoint(model: ColorizationCNN, checkpoint_path: str, device: torch.device) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    return checkpoint


@torch.no_grad()
def colorize_grayscale_image(
    model: ColorizationCNN,
    image_path: str,
    output_path: str,
    image_size: int,
    device: torch.device,
) -> None:
    source = Image.open(image_path).convert("L")
    source_resized = resize(source, [image_size, image_size], interpolation=InterpolationMode.BICUBIC)

    l_input_01 = to_tensor(source_resized).squeeze(0).numpy().astype(np.float32)
    l_input = l_input_01 * 100.0
    l_norm = normalize_l(l_input)
    l_tensor = torch.from_numpy(l_norm).unsqueeze(0).unsqueeze(0).to(device)

    predicted_ab_norm = model(l_tensor).squeeze(0).cpu().numpy()
    predicted_ab = denormalize_ab(predicted_ab_norm.transpose(1, 2, 0))
    lab = np.concatenate([denormalize_l(l_norm)[..., None], predicted_ab], axis=2)
    rgb = (lab2rgb(lab).clip(0, 1) * 255).astype(np.uint8)

    colorized = Image.fromarray(rgb)
    colorized = colorized.resize(source.size, Image.BICUBIC)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    colorized.save(output_path)

