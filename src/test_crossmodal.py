
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from tqdm import tqdm

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve
)

from data.distorted_dataset import DistortedDataset

from models.crossmodal_anomaly import (
    CrossModalAnomaly
)


ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = ROOT / "data" / "dataset"

FEATURES_DIR = (
    ROOT / "results" / "crossmodal" / "features"
)

RESULTS_DIR = (
    ROOT / "results" / "crossmodal" / "test"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

VARIANTS = [
    "original",
    "jpeg50",
    "resize05",
    "screenshot",
    "text_overlay"
]

MASK_THRESHOLD = 0.5


def image_score(score_map):

    pixels = score_map.reshape(-1)

    k = max(1, int(len(pixels) * 0.01))

    return float(
        np.partition(pixels, -k)[-k:].mean()
    )


def predict(model, sample):

    path = Path(sample["path"])

    relative = path.resolve().relative_to(
        DATASET_DIR.resolve()
    )

    feature_path = (
        FEATURES_DIR / relative.with_suffix(".npy")
    )

    features = np.load(feature_path)

    return model.predict(features)


def calibrate(model, variant):

    dataset = DistortedDataset(
        split="val",
        variant=variant
    )

    scores = []

    for sample in dataset:

        if int(sample["label"]) != 0:
            continue

        score_map = predict(model, sample)

        scores.append(image_score(score_map))

    scores = sorted(scores, reverse=True)

    allowed = int(len(scores) * 0.01)

    threshold = scores[allowed]

    fpr = np.mean(
        np.asarray(scores) > threshold
    )

    print(
        f"{variant}: threshold={threshold:.6f}, "
        f"validation FPR={fpr:.4f}"
    )

    return float(threshold)


def save_example(
    sample,
    score_map,
    prediction,
    target,
    valid,
    output_path
):

    image = Image.open(
        sample["path"]
    ).convert("RGB").resize((224, 224))

    fig, axes = plt.subplots(
        1, 5, figsize=(15, 3)
    )

    axes[0].imshow(image)
    axes[0].set_title("Image")

    axes[1].imshow(target, cmap="gray")
    axes[1].set_title("Ground truth")

    axes[2].imshow(
        score_map,
        cmap="jet",
        vmin=0,
        vmax=1
    )
    axes[2].set_title("Anomaly map")

    axes[3].imshow(
        prediction & valid,
        cmap="gray"
    )
    axes[3].set_title("Prediction")

    axes[4].imshow(~valid, cmap="gray")
    axes[4].set_title("Excluded pixels")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


def evaluate(
    model,
    variant,
    fixed_threshold,
    adaptive_threshold
):

    dataset = DistortedDataset(
        split="test",
        variant=variant
    )

    output_dir = RESULTS_DIR / variant

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    labels = []
    scores = []

    ious = []
    f1_scores = []

    pixel_targets = []
    pixel_scores = []

    rows = []

    saved = {0: 0, 1: 0}

    for sample in tqdm(
        dataset,
        desc=f"Testing {variant}"
    ):

        label = int(sample["label"])

        target = (
            sample["mask"].numpy().squeeze() >= 0.5
        )

        valid = (
            sample["valid"].numpy().squeeze().astype(bool)
        )

        score_map = predict(model, sample)

        prediction = score_map >= MASK_THRESHOLD

        score = image_score(score_map)

        labels.append(label)
        scores.append(score)

        pixel_targets.append(
            target[valid].astype(np.uint8)
        )

        pixel_scores.append(
            score_map[valid]
        )

        iou = None
        f1 = None

        if label == 1 and np.any(target & valid):

            intersection = np.sum(
                prediction & target & valid
            )

            union = np.sum(
                (prediction | target) & valid
            )

            pred_area = np.sum(
                prediction & valid
            )

            target_area = np.sum(
                target & valid
            )

            iou = float(
                intersection / max(union, 1)
            )

            f1 = float(
                2 * intersection /
                max(pred_area + target_area, 1)
            )

            ious.append(iou)
            f1_scores.append(f1)

        rows.append({
            "file": str(sample["path"]),
            "base_id": int(sample["base_id"]),
            "label": label,
            "score": score,
            "iou": iou,
            "f1": f1,
            "valid_fraction": float(valid.mean()),
            "fixed_detected": int(
                score > fixed_threshold
            ),
            "adaptive_detected": int(
                score > adaptive_threshold
            )
        })

        limit = 5 if label == 1 else 2

        if saved[label] < limit:

            save_example(
                sample,
                score_map,
                prediction,
                target,
                valid,
                output_dir /
                f"example_{label}_{saved[label]}.png"
            )

            saved[label] += 1

    labels = np.asarray(labels)

    scores = np.asarray(scores)

    real = labels == 0
    edited = labels == 1

    fixed = scores > fixed_threshold

    adaptive = scores > adaptive_threshold

    fpr, tpr, _ = roc_curve(
        labels, scores
    )

    result = {
        "variant": variant,
        "test_images": len(labels),

        "roc_auc": float(
            roc_auc_score(labels, scores)
        ),

        "ap": float(
            average_precision_score(labels, scores)
        ),

        "mean_iou": float(np.mean(ious)),

        "mean_f1": float(np.mean(f1_scores)),

        "pixel_ap": float(
            average_precision_score(
                np.concatenate(pixel_targets),
                np.concatenate(pixel_scores)
            )
        ),

        "tpr_at_fpr_1pct": float(
            np.max(tpr[fpr <= 0.01])
        ),

        "fixed_threshold": fixed_threshold,

        "fixed_fpr": float(
            fixed[real].mean()
        ),

        "fixed_tpr": float(
            fixed[edited].mean()
        ),

        "adaptive_threshold": adaptive_threshold,

        "adaptive_fpr": float(
            adaptive[real].mean()
        ),

        "adaptive_tpr": float(
            adaptive[edited].mean()
        ),

        "iou_above_01": float(
            np.mean(np.asarray(ious) > 0.1)
        ),

        "localized_edits": len(ious),

        "skipped_edits": int(
            edited.sum() - len(ious)
        )
    }

    with open(
        output_dir / "per_image.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    np.savez(
        output_dir / "roc.npz",
        fpr=fpr,
        tpr=tpr
    )

    return result


def main():

    model = CrossModalAnomaly().load()

    fixed_threshold = calibrate(
        model, "original"
    )

    results = []

    for variant in VARIANTS:

        print("\n" + "=" * 50)
        print("VARIANT:", variant)
        print("=" * 50)

        adaptive_threshold = (
            fixed_threshold
            if variant == "original"
            else calibrate(model, variant)
        )

        result = evaluate(
            model,
            variant,
            fixed_threshold,
            adaptive_threshold
        )

        results.append(result)

        for key, value in result.items():
            print(f"{key}: {value}")

    original_iou = results[0]["mean_iou"]

    for result in results:

        result["delta_iou"] = (
            result["mean_iou"] - original_iou
        )

        result["iou_drop_percent"] = (
            100 *
            (original_iou - result["mean_iou"]) /
            max(original_iou, 1e-8)
        )

    with open(
        RESULTS_DIR / "summary.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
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
            indent=2,
            ensure_ascii=False
        )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        VARIANTS,
        [r["mean_iou"] for r in results]
    )

    ax.set_ylabel("Mean IoU")
    ax.set_title("Cross-modal localization")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    fig.savefig(
        RESULTS_DIR / "localization.png",
        dpi=200
    )

    plt.close(fig)

    print("\nCROSSMODAL TEST COMPLETE")

    print("Results:", RESULTS_DIR)


if __name__ == "__main__":
    main()
