
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import test_fusion as fusion
import test_crossmodal as evaluation

from test_ablation import AblationAnomaly


ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "results" / "fusion_text"

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_PATH = (
    ROOT / "results" / "ablation"
    / "A2_text" / "mahalanobis.npz"
)


def load_text_model():

    model = AblationAnomaly([1])

    with np.load(MODEL_PATH) as data:

        assert data["indices"].tolist() == [1]

        model.mean = data["mean"]

        model.inv_cov = data["inv_cov"]

        model.center = float(
            data["center"]
        )

        model.scale = float(
            data["scale"]
        )

    print("A2 text model loaded")

    print("Mean:", model.mean)
    print("Center:", model.center)
    print("Scale:", model.scale)

    return model


class TextFusionDetector(fusion.FusionDetector):

    def __init__(self):

        super().__init__()

        self.crossmodal = load_text_model()


def compare_results():

    paths = {
        "CLIP": (
            ROOT / "results" / "fusion"
            / "visual_baseline" / "summary.csv"
        ),

        "CLIP + A7": (
            ROOT / "results" / "fusion"
            / "best_mixed" / "summary.csv"
        ),

        "CLIP + A2": (
            RESULTS_DIR / "best_mixed"
            / "summary.csv"
        )
    }

    frames = []

    for method, path in paths.items():

        df = pd.read_csv(path)

        df["method"] = method

        frames.append(df)

    comparison = pd.concat(
        frames,
        ignore_index=True
    )

    comparison.to_csv(
        RESULTS_DIR / "comparison.csv",
        index=False
    )

    metrics = [
        "roc_auc",
        "ap",
        "mean_iou",
        "mean_f1",
        "pixel_ap",
        "tpr_at_fpr_1pct"
    ]

    original = comparison[
        comparison["variant"] == "original"
    ][["method"] + metrics]

    original.to_csv(
        RESULTS_DIR / "original_comparison.csv",
        index=False
    )

    averages = comparison.groupby(
        "method",
        sort=False
    )[metrics].mean()

    averages.to_csv(
        RESULTS_DIR / "average_comparison.csv"
    )

    for metric in [
        "mean_iou",
        "roc_auc",
        "pixel_ap",
        "tpr_at_fpr_1pct"
    ]:

        pivot = comparison.pivot(
            index="variant",
            columns="method",
            values=metric
        )

        pivot = pivot.reindex(
            evaluation.VARIANTS
        )

        pivot = pivot[
            ["CLIP", "CLIP + A7", "CLIP + A2"]
        ]

        ax = pivot.plot(
            kind="bar",
            figsize=(10, 5),
            width=0.8
        )

        ax.set_ylabel(metric)

        ax.set_title(
            f"Fusion comparison: {metric}"
        )

        ax.set_xlabel("Distortion")

        ax.tick_params(
            axis="x",
            rotation=15
        )

        ax.grid(
            axis="y",
            alpha=0.25
        )

        plt.tight_layout()

        plt.savefig(
            RESULTS_DIR / f"{metric}.png",
            dpi=300
        )

        plt.close()

    print("\nORIGINAL IMAGES:")

    print(
        original.round(5).to_string(index=False)
    )

    print("\nAVERAGE ACROSS VARIANTS:")

    print(
        averages.round(5).to_string()
    )


def main():

    # Все новые результаты сохраняются
    # отдельно от предыдущих экспериментов

    fusion.RESULTS_DIR = RESULTS_DIR

    model = TextFusionDetector()

    # Подбор веса и порога
    # только на валидационной выборке

    settings = fusion.tune(model)

    evaluation.predict = (
        lambda detector, sample:
        detector.predict(sample)
    )

    fusion.run_test(
        model,
        "visual_baseline",
        settings["visual_baseline"]
    )

    fusion.run_test(
        model,
        "best_mixed",
        settings["best_mixed"]
    )

    compare_results()

    print("\nTEXT FUSION TEST COMPLETE")

    print("Results:", RESULTS_DIR)


if __name__ == "__main__":
    main()
