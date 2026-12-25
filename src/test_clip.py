
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve
)
from tqdm import tqdm

from data.dataset_loader import EditDataset
from models.clip_probe import CLIPEditDetector


ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "results" / "clip" / "test"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

WEIGHTS_PATH = (
    ROOT / "weights" / "clip" / "best_decoder.pt"
)

DEVICE = torch.device("cuda")
BATCH_SIZE = 4
MASK_THRESHOLD = 0.5


# ==========================================
# СОХРАНЕНИЕ ВИЗУАЛЬНЫХ ПРИМЕРОВ
# ==========================================

def save_example(image, mask, probability, index):

    image = image.permute(1, 2, 0).numpy()
    mask = mask.squeeze().numpy()
    probability = probability.squeeze().numpy()

    prediction = probability >= MASK_THRESHOLD

    fig, axes = plt.subplots(1, 4, figsize=(14, 4))

    axes[0].imshow(image)
    axes[0].set_title("Input image")

    axes[1].imshow(mask, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Ground truth")

    axes[2].imshow(
        probability,
        cmap="jet",
        vmin=0,
        vmax=1
    )
    axes[2].set_title("Probability map")

    axes[3].imshow(prediction, cmap="gray")
    axes[3].set_title("Predicted mask")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / f"example_{index:03d}.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# ПОЛУЧЕНИЕ ОЦЕНОК ИЗОБРАЖЕНИЙ
# ==========================================

def image_scores(probabilities):

    flat = probabilities.flatten(1)

    # Среднее значение верхнего 1% пикселей
    k = max(1, int(flat.shape[1] * 0.01))

    return flat.topk(k, dim=1).values.mean(dim=1)


# ==========================================
# КАЛИБРОВКА ПОРОГА НА VALIDATION
# ==========================================

@torch.no_grad()
def calibrate_threshold(model):

    dataset = EditDataset(split="val")

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    real_scores = []

    for batch in tqdm(loader, desc="Calibration"):

        images = batch["image"].to(DEVICE)

        probabilities = torch.sigmoid(model(images))

        scores = image_scores(probabilities).cpu().numpy()

        labels = batch["label"].numpy()

        real_scores.extend(scores[labels == 0])

    # Порог, допускающий не более 1%
    # ложных срабатываний на validation
    real_scores = np.sort(real_scores)[::-1]

    allowed = int(len(real_scores) * 0.01)

    threshold = float(real_scores[allowed])

    return threshold


# ==========================================
# ТЕСТИРОВАНИЕ
# ==========================================

@torch.no_grad()
def main():

    print("Loading model...")

    model = CLIPEditDetector().to(DEVICE)

    checkpoint = torch.load(
        WEIGHTS_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.decoder.load_state_dict(
        checkpoint["decoder"]
    )

    model.eval()

    print("Best epoch:", checkpoint["epoch"])

    threshold = calibrate_threshold(model)

    print("Image threshold:", threshold)

    dataset = EditDataset(split="test")

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    labels_all = []
    scores_all = []

    pixel_labels = []
    pixel_scores = []

    iou_all = []
    f1_all = []

    example_count = 0
    real_example_count = 0

    for batch in tqdm(loader, desc="Testing"):

        images = batch["image"].to(DEVICE)
        masks = batch["mask"].to(DEVICE)

        logits = model(images)
        probabilities = torch.sigmoid(logits)

        scores = image_scores(probabilities)

        predictions = probabilities >= MASK_THRESHOLD
        targets = masks >= 0.5

        labels_all.extend(batch["label"].tolist())
        scores_all.extend(scores.cpu().tolist())

        pixel_labels.append(
            targets.cpu().numpy().flatten()
        )

        pixel_scores.append(
            probabilities.cpu().numpy().flatten()
        )

        for i in range(images.size(0)):

            label = batch["label"][i].item()

            if label == 0:

                if real_example_count < 3:

                    save_example(
                        batch["image"][i],
                        batch["mask"][i],
                        probabilities[i].cpu(),
                        100 + real_example_count
                    )

                    real_example_count += 1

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

            iou_all.append(iou)
            f1_all.append(f1)

            # Сохраняем первые 10 изменённых
            # изображений без отбора по качеству
            if example_count < 10:

                save_example(
                    batch["image"][i],
                    batch["mask"][i],
                    probabilities[i].cpu(),
                    example_count
                )

                example_count += 1

    labels_all = np.asarray(labels_all)
    scores_all = np.asarray(scores_all)

    pixel_labels = np.concatenate(pixel_labels)
    pixel_scores = np.concatenate(pixel_scores)

    # Метрики обнаружения
    auc = roc_auc_score(labels_all, scores_all)

    ap = average_precision_score(
        labels_all, scores_all
    )

    fpr, tpr, _ = roc_curve(
        labels_all, scores_all,
        drop_intermediate=False
    )

    tpr_at_fpr1 = float(
        np.max(tpr[fpr <= 0.01])
    )

    # Реальное качество при пороге,
    # установленном на validation
    detected = scores_all > threshold

    actual_fpr = float(
        detected[labels_all == 0].mean()
    )

    actual_tpr = float(
        detected[labels_all == 1].mean()
    )

    metrics = {
        "best_epoch": int(checkpoint["epoch"]),
        "test_images": len(dataset),
        "roc_auc": float(auc),
        "ap": float(ap),
        "mean_iou": float(np.mean(iou_all)),
        "mean_f1": float(np.mean(f1_all)),
        "pixel_ap": float(
            average_precision_score(
                pixel_labels,
                pixel_scores
            )
        ),
        "tpr_at_fpr_1pct": tpr_at_fpr1,
        "calibrated_threshold": threshold,
        "actual_test_fpr": actual_fpr,
        "actual_test_tpr": actual_tpr,
        "iou_above_01": float(
            np.mean(np.asarray(iou_all) > 0.1)
        )
    }

    # Сохраняем метрики
    with open(
        RESULTS_DIR / "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(metrics, file, indent=4)

    # Строим ROC-кривую
    plt.figure(figsize=(6, 6))

    plt.plot(
        fpr,
        tpr,
        label=f"CLIP (AUC = {auc:.4f})"
    )

    plt.plot(
        [0, 1], [0, 1],
        linestyle="--"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC curve")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.savefig(
        RESULTS_DIR / "roc_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nTESTING COMPLETE")

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nResults:", RESULTS_DIR)


if __name__ == "__main__":
    main()
