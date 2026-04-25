from __future__ import annotations

import torch

from colorization.inference import colorize_grayscale_image, load_checkpoint
from colorization.model import ColorizationCNN

CONFIG = {
    "checkpoint": "./checkpoints/best.pt",
    "input": "./example_gray.png",
    "output": "./example_colorized.png",
    "image_size": 96,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}


def main() -> None:
    device = torch.device(CONFIG["device"])
    model = ColorizationCNN().to(device).eval()
    checkpoint = load_checkpoint(model, str(CONFIG["checkpoint"]), device)
    image_size = int(checkpoint.get("image_size", int(CONFIG["image_size"])))
    colorize_grayscale_image(
        model,
        str(CONFIG["input"]),
        str(CONFIG["output"]),
        image_size,
        device,
    )
    print(f"Saved colorized image to: {CONFIG['output']}")


if __name__ == "__main__":
    main()
