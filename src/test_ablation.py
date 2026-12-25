
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.special import expit

import test_crossmodal as evaluation

from models.crossmodal_anomaly import (
    REGULARIZATION,
    feature_path
)


ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = ROOT / "data" / "dataset"

RESULTS_DIR = ROOT / "results" / "ablation"

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CONFIGURATIONS = {
    "A1_visual": [0],
    "A2_text": [1],
    "A3_deviation": [2],
    "A4_visual_text": [0, 1],
    "A5_visual_deviation": [0, 2],
    "A6_text_deviation": [1, 2],
    "A7_all": [0, 1, 2]
}

# Сохраняем исходную функцию оценки
evaluation.MASK_THRESHOLD = 0.5


class AblationAnomaly:

    def __init__(self, indices):

        self.indices = indices

        self.mean = None
        self.inv_cov = None
        self.center = None
        self.scale = None

    def fit(self, features):

        features = np.asarray(
            features,
            dtype=np.float64
        )

        features = features[..., self.indices]

        dimension = len(self.indices)

        features = features.reshape(
            -1, dimension
        )

        self.mean = features.mean(axis=0)

        covariance = np.atleast_2d(
            np.cov(features, rowvar=False)
        )

        covariance += (
            REGULARIZATION *
            np.eye(dimension)
        )

        self.inv_cov = np.linalg.inv(
            covariance
        )

        distances = self.distance(features)

        self.center = float(
            np.median(distances)
        )

        self.scale = float(
            max(
                np.percentile(distances, 75)
                - np.percentile(distances, 25),
                1e-6
            )
        )

    def distance(self, features):

        diff = features - self.mean

        squared = np.einsum(
            "...i,ij,...j->...",
            diff,
            self.inv_cov,
            diff
        )

        return np.sqrt(
            np.maximum(squared, 0)
        )

    def predict(self, features, size=224):

        features = np.asarray(
            features,
            dtype=np.float64
        )

        features = features[..., self.indices]

        distances = self.distance(features)

        normalized = (
            distances - self.center
        ) / self.scale

        anomaly = expit(normalized)

        return cv2.resize(
            anomaly.astype(np.float32),
            (size, size),
            interpolation=cv2.INTER_LINEAR
        )

    def save(self, path):

        np.savez(
            path,
            indices=self.indices,
            mean=self.mean,
            inv_cov=self.inv_cov,
            center=self.center,
            scale=self.scale
        )


def load_training_features():

    with open(
        DATASET_DIR / "variants.csv",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        rows = list(csv.DictReader(file))

    train_rows = [
        row for row in rows
        if row["split"] == "train"
        and row["class"] == "real"
        and row["variant"] == "original"
    ]

    assert len(train_rows) == 300

    features = []

    for row in train_rows:

        array = np.load(
            feature_path(row)
        )

        assert array.shape == (4, 4, 3)
        assert np.isfinite(array).all()

        features.append(array)

    features = np.stack(features)

    print(
        "Training features:",
        features.shape
    )

    return features


def run_configuration(
    name,
    indices,
    training_features
):

    print("\n" + "=" * 60)
    print("CONFIGURATION:", name)
    print("Features:", indices)
    print("=" * 60)

    output_dir = RESULTS_DIR / name

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    model = AblationAnomaly(indices)

    model.fit(training_features)

    model.save(
        output_dir / "mahalanobis.npz"
    )

    print("Mean:", model.mean)
    print("Center:", model.center)
    print("Scale:", model.scale)

    evaluation.RESULTS_DIR = output_dir

    fixed_threshold = evaluation.calibrate(
        model,
        "original"
    )

    results = []

    for variant in evaluation.VARIANTS:

        print("\nVARIANT:", variant)

        adaptive_threshold = (
            fixed_threshold
            if variant == "original"
            else evaluation.calibrate(
                model, variant
            )
        )

        result = evaluation.evaluate(
            model,
            variant,
            fixed_threshold,
            adaptive_threshold
        )

        result["configuration"] = name

        result["feature_count"] = len(indices)

        results.append(result)

        print(
            "ROC-AUC:",
            round(result["roc_auc"], 5)
        )

        print(
            "Mean IoU:",
            round(result["mean_iou"], 5)
        )

        print(
            "Pixel AP:",
            round(result["pixel_ap"], 5)
        )

    original_iou = results[0]["mean_iou"]

    for result in results:

        result["delta_iou"] = (
            result["mean_iou"] - original_iou
        )

        result["iou_drop_percent"] = (
            100 *
            (original_iou - result["mean_iou"])
            / max(original_iou, 1e-8)
        )

    pd.DataFrame(results).to_csv(
        output_dir / "summary.csv",
        index=False
    )

    with open(
        output_dir / "summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=2
        )

    return results


def create_plots(df):

    original = df[
        df["variant"] == "original"
    ]

    metrics = [
        ("roc_auc", "ROC-AUC"),
        ("mean_iou", "Mean IoU"),
        ("pixel_ap", "Pixel AP")
    ]

    for metric, title in metrics:

        fig, ax = plt.subplots(
            figsize=(10, 5)
        )

        ax.bar(
            original["configuration"],
            original[metric]
        )

        if metric == "roc_auc":

            ax.axhline(
                0.5,
                color="gray",
                linestyle="--",
                label="Random ranking"
            )

            ax.legend()

        ax.set_ylabel(title)

        ax.set_title(
            f"Ablation study: {title}"
        )

        ax.tick_params(
            axis="x",
            rotation=30
        )

        ax.grid(
            axis="y",
            alpha=0.25
        )

        fig.tight_layout()

        fig.savefig(
            RESULTS_DIR / f"{metric}.png",
            dpi=300
        )

        plt.close(fig)


def main():

    training_features = (
        load_training_features()
    )

    all_results = []

    for name, indices in CONFIGURATIONS.items():

        results = run_configuration(
            name,
            indices,
            training_features
        )

        all_results.extend(results)

        # Промежуточное сохранение
        pd.DataFrame(all_results).to_csv(
            RESULTS_DIR / "summary.csv",
            index=False
        )

    df = pd.DataFrame(all_results)

    assert len(df) == 35

    df.to_csv(
        RESULTS_DIR / "summary.csv",
        index=False
    )

    original = df[
        df["variant"] == "original"
    ][
        [
            "configuration",
            "roc_auc",
            "ap",
            "mean_iou",
            "mean_f1",
            "pixel_ap"
        ]
    ]

    original.to_csv(
        RESULTS_DIR / "original_comparison.csv",
        index=False
    )

    averages = df.groupby(
        "configuration",
        sort=False
    )[
        [
            "roc_auc",
            "ap",
            "mean_iou",
            "mean_f1",
            "pixel_ap"
        ]
    ].mean()

    averages.to_csv(
        RESULTS_DIR / "average_comparison.csv"
    )

    create_plots(df)

    print("\nORIGINAL IMAGES:")

    print(
        original.round(5).to_string(index=False)
    )

    print("\nAVERAGE ACROSS VARIANTS:")

    print(
        averages.round(5).to_string()
    )

    print("\nABLATION TEST COMPLETE")

    print("Results:", RESULTS_DIR)


if __name__ == "__main__":
    main()
