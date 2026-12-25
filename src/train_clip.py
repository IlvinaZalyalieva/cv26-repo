
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset_loader import EditDataset
from models.clip_probe import CLIPEditDetector


# ==========================================
# НАСТРОЙКИ ОБУЧЕНИЯ
# ==========================================

SEED = 42
EPOCHS = 20
BATCH_SIZE = 4
LEARNING_RATE = 0.001

ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "results" / "clip"
WEIGHTS_DIR = ROOT / "weights" / "clip"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# ВОСПРОИЗВОДИМОСТЬ
# ==========================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ==========================================
# ФУНКЦИЯ ПОТЕРЬ
# ==========================================

def calculate_loss(logits, masks):

    # Бинарная кросс-энтропия
    bce = F.binary_cross_entropy_with_logits(
        logits, masks
    )

    # Вероятности генеративной правки
    probabilities = torch.sigmoid(logits)

    probabilities = probabilities.flatten(1)
    targets = masks.flatten(1)

    intersection = (
        probabilities * targets
    ).sum(dim=1)

    dice = (
        2 * intersection + 1e-6
    ) / (
        probabilities.sum(dim=1)
        + targets.sum(dim=1)
        + 1e-6
    )

    dice_loss = 1 - dice.mean()

    return bce + dice_loss


# ==========================================
# ОБУЧЕНИЕ ОДНОЙ ЭПОХИ
# ==========================================

def train_epoch(model, loader, optimizer, device):

    model.train()

    total_loss = 0

    progress = tqdm(
        loader,
        desc="Training",
        leave=False
    )

    for batch in progress:

        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)

        loss = calculate_loss(logits, masks)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * images.size(0)

        progress.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    return total_loss / len(loader.dataset)


# ==========================================
# ВАЛИДАЦИЯ
# ==========================================

@torch.no_grad()
def validate(model, loader, device):

    model.eval()

    total_loss = 0

    iou_scores = []
    f1_scores = []

    for batch in tqdm(
        loader,
        desc="Validation",
        leave=False
    ):

        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        labels = batch["label"].to(device)

        logits = model(images)

        loss = calculate_loss(logits, masks)

        total_loss += loss.item() * images.size(0)

        probabilities = torch.sigmoid(logits)

        predictions = probabilities >= 0.5
        targets = masks >= 0.5

        # Метрики локализации считаем
        # только на изменённых изображениях
        for i in range(images.size(0)):

            if labels[i].item() == 0:
                continue

            pred = predictions[i]
            target = targets[i]

            intersection = (
                pred & target
            ).sum().item()

            union = (
                pred | target
            ).sum().item()

            iou = intersection / max(union, 1)

            f1 = (
                2 * intersection
            ) / max(
                pred.sum().item()
                + target.sum().item(),
                1
            )

            iou_scores.append(iou)
            f1_scores.append(f1)

    return {
        "loss": total_loss / len(loader.dataset),
        "iou": float(np.mean(iou_scores)),
        "f1": float(np.mean(f1_scores))
    }


# ==========================================
# ОСНОВНОЙ ПРОЦЕСС ОБУЧЕНИЯ
# ==========================================

def main():

    set_seed(SEED)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    device = torch.device("cuda")

    print("Device:", torch.cuda.get_device_name(0))

    # Загружаем данные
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

    print("Loading CLIP model...")

    model = CLIPEditDetector().to(device)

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

    print("Starting training...")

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

        # Сохраняем лучшую версию декодера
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

    print("\nTRAINING COMPLETE")
    print(f"Best validation IoU: {best_iou:.4f}")
    print(f"Total time: {total_time / 60:.2f} min")
    print("History:", history_path)


if __name__ == "__main__":
    main()
