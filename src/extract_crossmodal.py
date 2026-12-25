
import json
import time
from pathlib import Path

import numpy as np

from PIL import Image
from tqdm import tqdm

from models.crossmodal import CrossModalExtractor


ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = ROOT / "data" / "dataset"

RESULTS_DIR = ROOT / "results" / "crossmodal"

CAPTIONS_PATH = RESULTS_DIR / "captions.jsonl"

FEATURES_DIR = RESULTS_DIR / "features"

FEATURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def main():

    with open(
        CAPTIONS_PATH,
        encoding="utf-8"
    ) as file:

        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    print("Total images:", len(records))

    assert len(records) == 4945

    pending = []

    for record in records:

        output_path = (
            FEATURES_DIR
            / Path(record["file"]).with_suffix(".npy")
        )

        if not output_path.exists():

            pending.append(record)

    print(
        "Already completed:",
        len(records) - len(pending)
    )

    print("Remaining:", len(pending))

    if not pending:

        print("ALL FEATURES COMPLETE")
        return

    extractor = CrossModalExtractor()

    start_time = time.time()

    for record in tqdm(
        pending,
        desc="Extracting features"
    ):

        image_path = (
            DATASET_DIR / record["file"]
        )

        output_path = (
            FEATURES_DIR
            / Path(record["file"]).with_suffix(".npy")
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with Image.open(image_path) as image:

            features = extractor.extract(
                image,
                record["caption"]
            ).numpy()

        assert features.shape == (4, 4, 3)

        assert np.isfinite(features).all()

        temporary_path = output_path.with_suffix(
            ".tmp.npy"
        )

        np.save(
            temporary_path,
            features.astype(np.float32)
        )

        temporary_path.replace(output_path)

    elapsed = time.time() - start_time

    print("\nALL FEATURES COMPLETE")

    print(
        f"Time: {elapsed / 60:.2f} min"
    )

    print("Results:", FEATURES_DIR)


if __name__ == "__main__":
    main()
