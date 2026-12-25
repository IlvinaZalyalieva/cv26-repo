
import csv
import time
from pathlib import Path

import torch

from torch.utils.data import DataLoader

from data.dataset_loader import EditDataset
from models.siglip_probe import SigLIPEditDetector

# Используем ту же методику обучения,
# что и для CLIP
from train_clip import (
    set_seed,
    train_epoch,
    validate
)


# ==========================================
# НАСТРОЙКИ ОБУЧЕНИЯ
# ==========================================

SEED = 42
EPOCHS = 20
BATCH_SIZE = 4
LEARNING_RATE = 0.001

ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "results" / "siglip"
WEIGHTS_DIR = ROOT / "weights" / "siglip"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# ОСНОВНОЙ ПРОЦЕСС ОБУЧЕНИЯ
# ==========================================

def main():

    set_seed(SEED)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    device = torch.device("cuda")

    print("Device:", torch.cuda.get_device_name(0))

    # Используем те же выборки, что и для CLIP
    train_dataset = EditDataset(split="train")
    val_dataset = EditDataset(split="val")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("Loading SigLIP model...")

    model = SigLIPEditDetector().to(device)

    # Обучаем только декодер
    optimizer = torch.optim.AdamW(
        model.decoder.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0001
    )

    best_iou = -1.0

    history_path = RESULTS_DIR / "history.csv"

    with open(
        history_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "epoch",
            "train_loss",
            "val_loss",
            "val_iou",
            "val_f1",
            "seconds"
        ])

    start_time = time.time()

    print("Starting SigLIP training...")

    for epoch in range(1, EPOCHS + 1):

        epoch_start = time.time()

        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            device
        )

        metrics = validate(
            model,
            val_loader,
            device
        )

        elapsed = time.time() - epoch_start

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train loss: {train_loss:.4f} | "
            f"Val loss: {metrics['loss']:.4f} | "
            f"IoU: {metrics['iou']:.4f} | "
            f"F1: {metrics['f1']:.4f} | "
            f"Time: {elapsed:.1f}s"
        )

        # Сохраняем историю обучения
        with open(
            history_path,
            "a",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                epoch,
                train_loss,
                metrics["loss"],
                metrics["iou"],
                metrics["f1"],
                elapsed
            ])

        # Сохраняем лучший декодер
        if metrics["iou"] > best_iou:

            best_iou = metrics["iou"]

            torch.save(
                {
                    "epoch": epoch,
                    "decoder": model.decoder.state_dict(),
                    "val_iou": best_iou,
                    "val_f1": metrics["f1"],
                    "seed": SEED
                },
                WEIGHTS_DIR / "best_decoder.pt"
            )

            print("Best decoder saved!")

    total_time = time.time() - start_time

    print("\nSIGLIP TRAINING COMPLETE")
    print(f"Best validation IoU: {best_iou:.4f}")
    print(f"Total time: {total_time / 60:.2f} min")
    print("History:", history_path)


if __name__ == "__main__":
    main()
