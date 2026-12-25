
import csv
from pathlib import Path

import numpy as np
import cv2

from scipy.special import expit


ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = ROOT / "data" / "dataset"

RESULTS_DIR = ROOT / "results" / "crossmodal"

FEATURES_DIR = RESULTS_DIR / "features"

MODEL_PATH = RESULTS_DIR / "mahalanobis.npz"

REGULARIZATION = 1e-4


class CrossModalAnomaly:

    def __init__(self):

        self.mean = None
        self.inv_cov = None
        self.center = None
        self.scale = None

    def fit(self, features):

        features = np.asarray(
            features,
            dtype=np.float64
        ).reshape(-1, 3)

        self.mean = features.mean(axis=0)

        covariance = np.cov(
            features,
            rowvar=False
        )

        covariance += (
            REGULARIZATION * np.eye(3)
        )

        self.inv_cov = np.linalg.inv(
            covariance
        )

        distances = self.distance(features)

        # Нормализация по подлинным
        # обучающим изображениям

        self.center = np.median(distances)

        self.scale = max(
            np.percentile(distances, 75)
            - np.percentile(distances, 25),
            1e-6
        )

    def distance(self, features):

        features = np.asarray(
            features,
            dtype=np.float64
        )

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

        distances = self.distance(features)

        normalized = (
            distances - self.center
        ) / self.scale

        anomaly = expit(normalized)

        anomaly_map = cv2.resize(
            anomaly.astype(np.float32),
            (size, size),
            interpolation=cv2.INTER_LINEAR
        )

        return anomaly_map

    def save(self, path=MODEL_PATH):

        np.savez(
            path,
            mean=self.mean,
            inv_cov=self.inv_cov,
            center=self.center,
            scale=self.scale
        )

    def load(self, path=MODEL_PATH):

        with np.load(path) as data:

            self.mean = data["mean"]

            self.inv_cov = data["inv_cov"]

            self.center = float(
                data["center"]
            )

            self.scale = float(
                data["scale"]
            )

        return self


def feature_path(row):

    return (
        FEATURES_DIR
        / Path(row["file"]).with_suffix(".npy")
    )


def main():

    with open(
        DATASET_DIR / "variants.csv",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        rows = list(csv.DictReader(file))

    # Используем только подлинные оригиналы
    # обучающей выборки

    train_rows = [
        row for row in rows
        if row["split"] == "train"
        and row["class"] == "real"
        and row["variant"] == "original"
    ]

    print(
        "Authentic training images:",
        len(train_rows)
    )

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

    model = CrossModalAnomaly()

    model.fit(features)

    model.save()

    print("Mean:", model.mean)

    print("Inverse covariance:")
    print(model.inv_cov)

    print("Center:", model.center)

    print("Scale:", model.scale)

    # Проверка построения карты

    anomaly_map = model.predict(
        features[0]
    )

    assert anomaly_map.shape == (224, 224)

    assert np.isfinite(anomaly_map).all()

    print(
        "Anomaly map shape:",
        anomaly_map.shape
    )

    print(
        "Anomaly map range:",
        float(anomaly_map.min()),
        float(anomaly_map.max())
    )

    print("Model saved:", MODEL_PATH)

    print("ANOMALY MODEL OK")


if __name__ == "__main__":
    main()
