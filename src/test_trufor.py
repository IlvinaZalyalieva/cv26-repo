
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve
)

import test_crossmodal as evaluation

from data.distorted_dataset import DistortedDataset


ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = ROOT / "data" / "dataset"

RESULTS_DIR = ROOT / "results" / "trufor"

PREDICTIONS_DIR = RESULTS_DIR / "predictions"

METRICS_DIR = RESULTS_DIR / "test"

METRICS_DIR.mkdir(parents=True, exist_ok=True)

VARIANTS = [
    "original",
    "jpeg50",
    "resize05",
    "screenshot",
    "text_overlay"
]

MASK_THRESHOLD = 0.5


class TruForDetector:

    def load_prediction(self, sample):

        relative_path = (
            Path(sample["path"])
            .resolve()
            .relative_to(DATASET_DIR.resolve())
        )

        prediction_path = (
            PREDICTIONS_DIR
            / relative_path.with_suffix(".npz")
        )

        with np.load(prediction_path) as data:

            score_map = data["map"].copy()

            native_score = float(data["score"])

        assert np.isfinite(score_map).all()
        assert np.isfinite(native_score)

        return score_map, native_score

    def predict(self, sample):

        score_map, _ = self.load_prediction(sample)

        score_map = cv2.resize(
            score_map,
            (224, 224),
            interpolation=cv2.INTER_LINEAR
        )

        return score_map.astype(np.float32)

    def native_score(self, sample):

        _, score = self.load_prediction(sample)

        return score


def collect_native_scores(detector, split, variant):

    dataset = DistortedDataset(
        split=split,
        variant=variant
    )

    scores = []
    labels = []

    for sample in dataset:

        scores.append(
            detector.native_score(sample)
        )

        labels.append(
            int(sample["label"])
        )

    return (
        np.asarray(scores),
        np.asarray(labels)
    )


def native_threshold(scores, labels):

    real_scores = np.sort(
        scores[labels == 0]
    )[::-1]

    allowed = int(len(real_scores) * 0.01)

    return float(real_scores[allowed])


def native_metrics(
    scores,
    labels,
    fixed_threshold,
    adaptive_threshold
):

    fpr, tpr, _ = roc_curve(
        labels,
        scores
    )

    fixed_predictions = scores > fixed_threshold

    adaptive_predictions = (
        scores > adaptive_threshold
    )

    return {
        "native_roc_auc": float(
            roc_auc_score(labels, scores)
        ),

        "native_ap": float(
            average_precision_score(labels, scores)
        ),

        "native_tpr_at_fpr_1pct": float(
            np.max(tpr[fpr <= 0.01])
        ),

        "native_fixed_threshold": fixed_threshold,

        "native_fixed_fpr": float(
            fixed_predictions[labels == 0].mean()
        ),

        "native_fixed_tpr": float(
            fixed_predictions[labels == 1].mean()
        ),

        "native_adaptive_threshold": adaptive_threshold,

        "native_adaptive_fpr": float(
            adaptive_predictions[labels == 0].mean()
        ),

        "native_adaptive_tpr": float(
            adaptive_predictions[labels == 1].mean()
        )
    }


def save_summary(rows):

    with open(
        METRICS_DIR / "summary.csv",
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

    with open(
        METRICS_DIR / "summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            rows,
            file,
            indent=2
        )


def compare_models():

    sources = {
        "CLIP": (
            ROOT / "results" / "clip"
            / "distortions" / "summary.csv"
        ),

        "SigLIP": (
            ROOT / "results" / "siglip"
            / "distortions" / "summary.csv"
        ),

        "TruFor": (
            METRICS_DIR / "summary.csv"
        )
    }

    frames = []

    for name, path in sources.items():

        frame = pd.read_csv(path)

        frame["method"] = name

        frames.append(frame)

    comparison = pd.concat(
        frames,
        ignore_index=True
    )

    columns = [
        "method",
        "variant",
        "roc_auc",
        "ap",
        "mean_iou",
        "mean_f1",
        "pixel_ap",
        "tpr_at_fpr_1pct",
        "fixed_fpr",
        "adaptive_fpr",
        "iou_above_01"
    ]

    comparison = comparison[columns]

    comparison.to_csv(
        METRICS_DIR / "comparison.csv",
        index=False
    )

    original = comparison[
        comparison["variant"] == "original"
    ]

    original.to_csv(
        METRICS_DIR / "original_comparison.csv",
        index=False
    )

    average = (
        comparison
        .groupby("method", sort=False)
        .mean(numeric_only=True)
        .reset_index()
    )

    average.to_csv(
        METRICS_DIR / "average_comparison.csv",
        index=False
    )

    metrics = {
        "roc_auc": "ROC-AUC",
        "mean_iou": "Mean IoU",
        "mean_f1": "Mean F1",
        "pixel_ap": "Pixel AP",
        "tpr_at_fpr_1pct": "TPR at FPR 1%"
    }

    for metric, title in metrics.items():

        table = comparison.pivot(
            index="variant",
            columns="method",
            values=metric
        )

        table = table.reindex(
            index=VARIANTS,
            columns=list(sources.keys())
        )

        ax = table.plot(
            kind="bar",
            figsize=(10, 5),
            width=0.8
        )

        ax.set_title(title)

        ax.set_xlabel("Distortion")

        ax.set_ylabel(title)

        ax.set_ylim(0, 1)

        ax.grid(
            axis="y",
            alpha=0.3
        )

        plt.xticks(rotation=15)

        plt.tight_layout()

        plt.savefig(
            METRICS_DIR / f"{metric}.png",
            dpi=200
        )

        plt.close()

    print("\nORIGINAL COMPARISON")

    print(original.to_string(index=False))

    print("\nAVERAGE COMPARISON")

    print(average.to_string(index=False))


def main():

    detector = TruForDetector()

    evaluation.predict = (
        lambda model, sample:
        model.predict(sample)
    )

    evaluation.RESULTS_DIR = METRICS_DIR

    evaluation.MASK_THRESHOLD = MASK_THRESHOLD

    fixed_threshold = evaluation.calibrate(
        detector,
        "original"
    )

    val_scores, val_labels = collect_native_scores(
        detector,
        "val",
        "original"
    )

    fixed_native_threshold = native_threshold(
        val_scores,
        val_labels
    )

    rows = []

    for variant in VARIANTS:

        print(f"\nEvaluating: {variant}")

        adaptive_threshold = evaluation.calibrate(
            detector,
            variant
        )

        result = evaluation.evaluate(
            detector,
            variant,
            fixed_threshold,
            adaptive_threshold
        )

        val_scores, val_labels = (
            collect_native_scores(
                detector,
                "val",
                variant
            )
        )

        adaptive_native_threshold = native_threshold(
            val_scores,
            val_labels
        )

        test_scores, test_labels = (
            collect_native_scores(
                detector,
                "test",
                variant
            )
        )

        result.update(
            native_metrics(
                test_scores,
                test_labels,
                fixed_native_threshold,
                adaptive_native_threshold
            )
        )

        rows.append(result)

    original_iou = rows[0]["mean_iou"]

    for row in rows:

        row["delta_iou"] = (
            row["mean_iou"] - original_iou
        )

        row["iou_drop_percent"] = (
            100 * (
                original_iou - row["mean_iou"]
            ) / max(original_iou, 1e-12)
        )

    save_summary(rows)

    compare_models()

    print("\nTRUFOR EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
