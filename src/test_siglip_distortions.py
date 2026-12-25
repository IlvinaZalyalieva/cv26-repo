
import csv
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

from data.distorted_dataset import (
    DistortedDataset,
    VARIANTS
)

from models.siglip_probe import SigLIPEditDetector


ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = (
    ROOT / "results" / "siglip" / "distortions"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

WEIGHTS_PATH = (
    ROOT / "weights" / "siglip" / "best_decoder.pt"
)

DEVICE = torch.device("cuda")
BATCH_SIZE = 4
MASK_THRESHOLD = 0.5
TARGET_FPR = 0.01


# Оценка изображения по верхнему 1% пикселей
def image_scores(probabilities):

    flat = probabilities.flatten(1)

    k = max(
        1,
        int(flat.shape[1] * 0.01)
    )

    return flat.topk(
        k,
        dim=1
    ).values.mean(dim=1)


# Калибровка порога на validation
@torch.no_grad()
def calibrate_threshold(model, variant):

    dataset = DistortedDataset(
        split="val",
        variant=variant
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    real_scores = []

    for batch in tqdm(
        loader,
        desc=f"Calibration {variant}"
    ):

        images = batch["image"].to(DEVICE)

        probabilities = torch.sigmoid(
            model(images)
        )

        scores = image_scores(
            probabilities
        ).cpu().numpy()

        labels = batch["label"].numpy()

        real_scores.extend(
            scores[labels == 0]
        )

    real_scores = np.sort(
        real_scores
    )[::-1]

    allowed = int(
        len(real_scores) * TARGET_FPR
    )

    threshold = float(
        real_scores[allowed]
    )

    validation_fpr = float(
        (real_scores > threshold).mean()
    )

    print(
        f"{variant}: threshold={threshold:.6f}, "
        f"validation FPR={validation_fpr:.4f}"
    )

    return threshold


# Сохранение визуальных примеров
def save_example(
    image,
    mask,
    probability,
    valid,
    destination
):

    image = image.permute(
        1, 2, 0
    ).numpy()

    mask = mask.squeeze().numpy()
    probability = probability.squeeze().numpy()
    valid = valid.squeeze().numpy()

    prediction = probability >= MASK_THRESHOLD

    fig, axes = plt.subplots(
        1, 5,
        figsize=(17, 4)
    )

    axes[0].imshow(image)
    axes[0].set_title("Input image")

    axes[1].imshow(
        mask,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[1].set_title("Ground truth")

    axes[2].imshow(
        probability,
        cmap="jet",
        vmin=0,
        vmax=1
    )

    axes[2].set_title("Probability map")

    axes[3].imshow(
        prediction,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[3].set_title("Predicted mask")

    axes[4].imshow(
        ~valid,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[4].set_title("Excluded pixels")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()

    plt.savefig(
        destination,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# Расчёт TPR и FPR
def threshold_metrics(labels, scores, threshold):

    detected = scores > threshold

    fpr = float(
        detected[labels == 0].mean()
    )

    tpr = float(
        detected[labels == 1].mean()
    )

    return fpr, tpr


# Тестирование одного типа искажения
@torch.no_grad()
def evaluate(
    model,
    variant,
    fixed_threshold,
    adaptive_threshold,
    example_keys
):

    output_dir = RESULTS_DIR / variant

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    dataset = DistortedDataset(
        split="test",
        variant=variant
    )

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

    per_image = []
    skipped_edits = 0

    for batch in tqdm(
        loader,
        desc=f"Testing {variant}"
    ):

        images = batch["image"].to(DEVICE)
        masks = batch["mask"].to(DEVICE)
        valid = batch["valid"].to(DEVICE)

        probabilities = torch.sigmoid(
            model(images)
        )

        scores = image_scores(
            probabilities
        )

        predictions = (
            probabilities >= MASK_THRESHOLD
        )

        targets = masks >= 0.5

        labels_all.extend(
            batch["label"].tolist()
        )

        scores_all.extend(
            scores.cpu().tolist()
        )

        # Исключаем перекрытые пиксели
        # из расчёта Pixel-AP
        pixel_labels.append(
            targets[valid].cpu().numpy()
        )

        pixel_scores.append(
            probabilities[valid].cpu().numpy()
        )

        for i in range(images.size(0)):

            label = int(
                batch["label"][i].item()
            )

            base_id = int(
                batch["base_id"][i].item()
            )

            pred = predictions[i] & valid[i]
            target = targets[i] & valid[i]

            score = float(scores[i].item())

            iou = None
            f1 = None

            # IoU и F1 считаем только
            # на изменённых изображениях
            if label == 1:

                if target.any():

                    intersection = (
                        pred & target
                    ).sum().item()

                    union = (
                        pred | target
                    ).sum().item()

                    iou = (
                        intersection / max(union, 1)
                    )

                    f1 = (
                        2 * intersection
                    ) / max(
                        pred.sum().item()
                        + target.sum().item(),
                        1
                    )

                    iou_all.append(iou)
                    f1_all.append(f1)

                else:
                    skipped_edits += 1

            per_image.append({
                "base_id": base_id,
                "label": label,
                "score": score,
                "iou": iou,
                "f1": f1,
                "valid_fraction": float(
                    valid[i].float().mean().item()
                ),
                "fixed_detected": int(
                    score > fixed_threshold
                ),
                "adaptive_detected": int(
                    score > adaptive_threshold
                )
            })

            # Одинаковые примеры для всех искажений
            if (base_id, label) in example_keys:

                save_example(
                    batch["image"][i],
                    batch["mask"][i],
                    probabilities[i].cpu(),
                    batch["valid"][i],
                    output_dir / (
                        f"example_{base_id}_{label}.png"
                    )
                )

    labels_all = np.asarray(labels_all)
    scores_all = np.asarray(scores_all)

    pixel_labels = np.concatenate(pixel_labels)
    pixel_scores = np.concatenate(pixel_scores)

    auc = roc_auc_score(
        labels_all,
        scores_all
    )

    ap = average_precision_score(
        labels_all,
        scores_all
    )

    fpr, tpr, _ = roc_curve(
        labels_all,
        scores_all,
        drop_intermediate=False
    )

    tpr_at_fpr1 = float(
        np.max(tpr[fpr <= TARGET_FPR])
    )

    fixed_fpr, fixed_tpr = threshold_metrics(
        labels_all,
        scores_all,
        fixed_threshold
    )

    adaptive_fpr, adaptive_tpr = threshold_metrics(
        labels_all,
        scores_all,
        adaptive_threshold
    )

    if not iou_all:
        raise ValueError(
            f"No visible edited regions: {variant}"
        )

    metrics = {
        "variant": variant,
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
        "fixed_threshold": fixed_threshold,
        "fixed_fpr": fixed_fpr,
        "fixed_tpr": fixed_tpr,
        "adaptive_threshold": adaptive_threshold,
        "adaptive_fpr": adaptive_fpr,
        "adaptive_tpr": adaptive_tpr,
        "iou_above_01": float(
            np.mean(np.asarray(iou_all) > 0.1)
        ),
        "localized_edits": len(iou_all),
        "skipped_edits": skipped_edits
    }

    with open(
        output_dir / "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    with open(
        output_dir / "per_image.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(per_image[0])
        )

        writer.writeheader()
        writer.writerows(per_image)

    return metrics, fpr, tpr


# Сравнительные графики
def save_charts(results, curves):

    names = [
        r["variant"]
        for r in results
    ]

    x = np.arange(len(names))

    # Качество локализации
    plt.figure(figsize=(10, 5))

    plt.bar(
        x - 0.2,
        [r["mean_iou"] for r in results],
        width=0.4,
        label="IoU"
    )

    plt.bar(
        x + 0.2,
        [r["mean_f1"] for r in results],
        width=0.4,
        label="F1"
    )

    plt.xticks(
        x,
        names,
        rotation=15
    )

    plt.ylabel("Metric value")
    plt.title("Localization under distortions")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "localization.png",
        dpi=300
    )

    plt.close()

    # Сравнение порогов обнаружения
    plt.figure(figsize=(10, 5))

    plt.bar(
        x - 0.2,
        [100 * r["fixed_fpr"] for r in results],
        width=0.4,
        label="Fixed threshold"
    )

    plt.bar(
        x + 0.2,
        [100 * r["adaptive_fpr"] for r in results],
        width=0.4,
        label="Adaptive threshold"
    )

    plt.axhline(
        1,
        linestyle="--",
        color="red",
        label="Target FPR = 1%"
    )

    plt.xticks(
        x,
        names,
        rotation=15
    )

    plt.ylabel("FPR (%)")
    plt.title("Threshold calibration")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "fpr_comparison.png",
        dpi=300
    )

    plt.close()

    # ROC-кривые
    plt.figure(figsize=(7, 7))

    for variant, fpr, tpr, auc in curves:

        plt.plot(
            fpr,
            tpr,
            label=f"{variant}: {auc:.3f}"
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC under distortions")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "roc_comparison.png",
        dpi=300
    )

    plt.close()


def main():

    print("Device:", DEVICE)
    print("Loading SigLIP...")

    model = SigLIPEditDetector().to(DEVICE)

    checkpoint = torch.load(
        WEIGHTS_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.decoder.load_state_dict(
        checkpoint["decoder"]
    )

    model.eval()

    print(
        "Best epoch:",
        checkpoint["epoch"]
    )

    # Порог на изображениях без искажений
    fixed_threshold = calibrate_threshold(
        model,
        "original"
    )

    # Выбираем примеры заранее,
    # не ориентируясь на качество предсказания
    reference = DistortedDataset(
        split="test",
        variant="original"
    )

    edited_keys = [
        (int(r["base_id"]), 1)
        for r in reference.samples
        if r["class"] == "edited"
    ][:5]

    real_keys = [
        (int(r["base_id"]), 0)
        for r in reference.samples
        if r["class"] == "real"
    ][:2]

    example_keys = set(
        edited_keys + real_keys
    )

    results = []
    curves = []

    for variant in VARIANTS:

        print("\n" + "=" * 50)
        print("VARIANT:", variant)
        print("=" * 50)

        if variant == "original":

            adaptive_threshold = fixed_threshold

        else:

            adaptive_threshold = calibrate_threshold(
                model,
                variant
            )

        metrics, fpr, tpr = evaluate(
            model,
            variant,
            fixed_threshold,
            adaptive_threshold,
            example_keys
        )

        results.append(metrics)

        curves.append((
            variant,
            fpr,
            tpr,
            metrics["roc_auc"]
        ))

        for key, value in metrics.items():
            print(f"{key}: {value}")

    original_iou = results[0]["mean_iou"]

    for row in results:

        row["delta_iou"] = (
            row["mean_iou"] - original_iou
        )

        row["iou_drop_percent"] = (
            100
            * (original_iou - row["mean_iou"])
            / max(original_iou, 1e-8)
        )

    # Общая таблица результатов
    with open(
        RESULTS_DIR / "summary.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0])
        )

        writer.writeheader()
        writer.writerows(results)

    with open(
        RESULTS_DIR / "summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    save_charts(results, curves)

    print("\nALL DISTORTION TESTS COMPLETE")
    print("Results:", RESULTS_DIR)


if __name__ == "__main__":
    main()

