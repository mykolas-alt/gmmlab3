from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from skimage.color import lab2rgb
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch.optim import Adam

from colorization.data import LoaderConfig, create_dataloaders, denormalize_ab, denormalize_l
from colorization.model import ColorizationCNN

CONFIG = {
    "data_root": "./data",
    "checkpoint_dir": "./checkpoints",
    "epochs": 20,
    "batch_size": 64,
    "lr": 1e-3,
    "image_size": 96,
    "num_workers": 2,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}


def run_epoch(
    model: ColorizationCNN,
    loader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Adam | None = None,
) -> float:
    train_mode = optimizer is not None
    model.train(train_mode)
    total_loss = 0.0

    for l_channel, ab_target in loader:
        l_channel = l_channel.to(device, non_blocking=True)
        ab_target = ab_target.to(device, non_blocking=True)

        if train_mode:
            optimizer.zero_grad(set_to_none=True)
        ab_pred = model(l_channel)
        loss = criterion(ab_pred, ab_target)
        if train_mode:
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * l_channel.size(0)

    return total_loss / len(loader.dataset)


def evaluate_test_metrics(
    model: ColorizationCNN,
    loader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_mae = 0.0
    total_psnr = 0.0
    total_ssim = 0.0
    image_count = 0

    with torch.no_grad():
        for l_channel, ab_target in loader:
            l_channel = l_channel.to(device, non_blocking=True)
            ab_target = ab_target.to(device, non_blocking=True)
            ab_pred = model(l_channel)
            loss = criterion(ab_pred, ab_target)
            batch_size = l_channel.size(0)
            total_loss += loss.item() * batch_size

            l_batch = l_channel.squeeze(1).cpu().numpy()
            pred_batch = ab_pred.cpu().numpy().transpose(0, 2, 3, 1)
            target_batch = ab_target.cpu().numpy().transpose(0, 2, 3, 1)

            for i in range(batch_size):
                pred_lab = np.concatenate(
                    [denormalize_l(l_batch[i])[..., None], denormalize_ab(pred_batch[i])],
                    axis=2,
                )
                target_lab = np.concatenate(
                    [denormalize_l(l_batch[i])[..., None], denormalize_ab(target_batch[i])],
                    axis=2,
                )
                pred_rgb = lab2rgb(pred_lab).clip(0.0, 1.0)
                target_rgb = lab2rgb(target_lab).clip(0.0, 1.0)

                total_mae += float(np.mean(np.abs(pred_rgb - target_rgb)))
                total_psnr += float(peak_signal_noise_ratio(target_rgb, pred_rgb, data_range=1.0))
                total_ssim += float(
                    structural_similarity(
                        target_rgb,
                        pred_rgb,
                        channel_axis=2,
                        data_range=1.0,
                    )
                )
                image_count += 1

    return {
        "test_loss": total_loss / len(loader.dataset),
        "test_mae": total_mae / image_count,
        "test_psnr": total_psnr / image_count,
        "test_ssim": total_ssim / image_count,
    }


def main() -> None:
    device = torch.device(CONFIG["device"])
    train_loader, test_loader = create_dataloaders(
        LoaderConfig(
            root=str(CONFIG["data_root"]),
            image_size=int(CONFIG["image_size"]),
            batch_size=int(CONFIG["batch_size"]),
            num_workers=int(CONFIG["num_workers"]),
        )
    )

    model = ColorizationCNN().to(device)
    optimizer = Adam(model.parameters(), lr=float(CONFIG["lr"]))
    criterion = nn.L1Loss()

    checkpoint_dir = Path(str(CONFIG["checkpoint_dir"]))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_path = checkpoint_dir / "best.pt"
    last_path = checkpoint_dir / "last.pt"

    best_test_loss = float("inf")
    history: list[dict[str, float]] = []

    for epoch in range(1, int(CONFIG["epochs"]) + 1):
        train_loss = run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        test_metrics = evaluate_test_metrics(model, test_loader, criterion, device)
        test_loss = test_metrics["test_loss"]
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "test_loss": test_loss,
                "test_mae": test_metrics["test_mae"],
                "test_psnr": test_metrics["test_psnr"],
                "test_ssim": test_metrics["test_ssim"],
            }
        )
        print(
            f"Epoch {epoch:03d} | train_loss={train_loss:.6f} | test_loss={test_loss:.6f} "
            f"| test_mae={test_metrics['test_mae']:.6f} | test_psnr={test_metrics['test_psnr']:.4f} "
            f"| test_ssim={test_metrics['test_ssim']:.4f}"
        )

        checkpoint = {
            "model_state": model.state_dict(),
            "epoch": epoch,
            "train_loss": train_loss,
            "test_loss": test_loss,
            "test_mae": test_metrics["test_mae"],
            "test_psnr": test_metrics["test_psnr"],
            "test_ssim": test_metrics["test_ssim"],
            "image_size": int(CONFIG["image_size"]),
        }
        torch.save(checkpoint, last_path)
        if test_loss < best_test_loss:
            best_test_loss = test_loss
            torch.save(checkpoint, best_path)

    config_path = checkpoint_dir / "train_config.json"
    config_path.write_text(
        json.dumps(
            {
                "data_root": str(CONFIG["data_root"]),
                "checkpoint_dir": str(CONFIG["checkpoint_dir"]),
                "epochs": int(CONFIG["epochs"]),
                "batch_size": int(CONFIG["batch_size"]),
                "lr": float(CONFIG["lr"]),
                "image_size": int(CONFIG["image_size"]),
                "num_workers": int(CONFIG["num_workers"]),
                "device": str(device),
                "best_test_loss": best_test_loss,
                "history": history,
            },
            indent=2,
        )
    )
    print(f"Saved checkpoints to: {checkpoint_dir.resolve()}")


if __name__ == "__main__":
    main()
