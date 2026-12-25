
import csv
import json
from pathlib import Path

import numpy as np
import torch

from tqdm import tqdm

import test_crossmodal as evaluation

from data.distorted_dataset import DistortedDataset
from models.clip_probe import CLIPEditDetector
from models.crossmodal_anomaly import CrossModalAnomaly


ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "results" / "fusion"

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

DEVICE = torch.device("cuda")

WEIGHTS = [
    0.0, 0.1, 0.2, 0.3, 0.4,
    0.5, 0.6, 0.7, 0.8, 0.9, 1.0
]

THRESHOLDS = np.arange(
    0.1, 0.91, 0.05
)

# Сохраняем исходную функцию
# межмодального предсказания

crossmodal_predict = evaluation.predict


class FusionDetector:

    def __init__(self):

        print("Loading CLIP detector...")

        self.visual = CLIPEditDetector().to(
            DEVICE
        )

        checkpoint = torch.load(
            ROOT / "weights" / "clip" /
            "best_decoder.pt",
            map_location="cpu",
            weights_only=True
        )

        self.visual.decoder.load_state_dict(
            checkpoint["decoder"]
        )

        self.visual.eval()

        print(
            "CLIP best epoch:",
            checkpoint["epoch"]
        )

        self.crossmodal = (
            CrossModalAnomaly().load()
        )

        self.weight = 1.0

    @torch.inference_mode()
    def components(self, sample):

        image = (
            sample["image"]
            .unsqueeze(0)
            .to(DEVICE)
        )

        visual_map = (
            self.visual(image)
            .sigmoid()
            .squeeze()
            .cpu()
            .numpy()
        )

        crossmodal_map = crossmodal_predict(
            self.crossmodal,
            sample
        )

        return visual_map, crossmodal_map

    def predict(self, sample):

        visual, crossmodal = self.components(
            sample
        )

        return (
            self.weight * visual
            + (1 - self.weight) * crossmodal
        )


def tune(model):

    dataset = DistortedDataset(
        split="val",
        variant="original"
    )

    records = []

    for sample in tqdm(
        dataset,
        desc="Preparing validation maps"
    ):

        if int(sample["label"]) != 1:
            continue

        visual, crossmodal = model.components(
            sample
        )

        target = (
            sample["mask"]
            .numpy()
            .squeeze() >= 0.5
        )

        valid = (
            sample["valid"]
            .numpy()
            .squeeze()
            .astype(bool)
        )

        records.append(
            (visual, crossmodal, target, valid)
        )

    print(
        "Validation edited images:",
        len(records)
    )

    rows = []

    for weight in tqdm(
        WEIGHTS,
        desc="Tuning fusion"
    ):

        combined = [
            (
                weight * visual
                + (1 - weight) * crossmodal,
                target,
                valid
            )
            for visual, crossmodal, target, valid
            in records
        ]

        for threshold in THRESHOLDS:

            ious = []

            for score, target, valid in combined:

                prediction = score >= threshold

                intersection = np.sum(
                    prediction & target & valid
                )

                union = np.sum(
                    (prediction | target) & valid
                )

                ious.append(
                    intersection / max(union, 1)
                )

            rows.append({
                "weight": float(weight),
                "threshold": float(threshold),
                "val_iou": float(np.mean(ious))
            })

    with open(
        RESULTS_DIR / "validation_search.csv",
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

    best = max(
        rows,
        key=lambda r: (
            r["val_iou"],
            r["weight"]
        )
    )

    visual_baseline = max(
        [r for r in rows if r["weight"] == 1.0],
        key=lambda r: r["val_iou"]
    )

    mixed = max(
        [r for r in rows if 0 < r["weight"] < 1],
        key=lambda r: r["val_iou"]
    )

    settings = {
        "best": best,
        "visual_baseline": visual_baseline,
        "best_mixed": mixed
    }

    with open(
        RESULTS_DIR / "settings.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(settings, file, indent=2)

    print("\nBEST SETTINGS:")

    print(json.dumps(settings, indent=2))

    return settings


def run_test(model, name, settings):

    model.weight = settings["weight"]

    evaluation.MASK_THRESHOLD = (
        settings["threshold"]
    )

    evaluation.RESULTS_DIR = (
        RESULTS_DIR / name
    )

    evaluation.RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nMETHOD:", name)

    print("Visual weight:", model.weight)

    print(
        "Mask threshold:",
        evaluation.MASK_THRESHOLD
    )

    fixed_threshold = evaluation.calibrate(
        model, "original"
    )

    results = []

    for variant in evaluation.VARIANTS:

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

        results.append(result)

        print(json.dumps(result, indent=2))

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

        result["visual_weight"] = model.weight

        result["mask_threshold"] = (
            evaluation.MASK_THRESHOLD
        )

    with open(
            evaluation.RESULTS_DIR / "summary.csv",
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
            evaluation.RESULTS_DIR / "summary.json",
            "w",
            encoding="utf-8"
    ) as file:

        json.dump(results, file, indent=2)

    return results


def main():
    model = FusionDetector()

    settings = tune(model)

    # Подключаем комбинированный детектор
    # к существующему скрипту оценки

    evaluation.predict = (
        lambda detector, sample:
        detector.predict(sample)
    )

    run_test(
        model,
        "visual_baseline",
        settings["visual_baseline"]
    )

    run_test(
        model,
        "best_mixed",
        settings["best_mixed"]
    )

    print("\nFUSION TEST COMPLETE")

    print("Results:", RESULTS_DIR)


if __name__ == "__main__":
    main()


