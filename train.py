from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam

from colorization.data import LoaderConfig, create_dataloaders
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
        test_loss = run_epoch(model, test_loader, criterion, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "test_loss": test_loss})
        print(f"Epoch {epoch:03d} | train_loss={train_loss:.6f} | test_loss={test_loss:.6f}")

        checkpoint = {
            "model_state": model.state_dict(),
            "epoch": epoch,
            "train_loss": train_loss,
            "test_loss": test_loss,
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
