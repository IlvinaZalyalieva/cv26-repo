
from pathlib import Path

import csv
import numpy as np
from PIL import Image
from tqdm import tqdm

from degrade import text_overlay
from common import save_mask


ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data" / "dataset"


def main():

    with open(
        DATASET / "variants.csv",
        encoding="utf-8-sig"
    ) as file:

        rows = list(csv.DictReader(file))

    originals = {
        (r["base_id"], r["class"]): r
        for r in rows
        if r["variant"] == "original"
    }

    variants = [
        r for r in rows
        if r["variant"] == "text_overlay"
    ]

    assert len(variants) == 989

    coverage = []

    for row in tqdm(variants, desc="Fixing text overlay"):

        key = (row["base_id"], row["class"])

        source = DATASET / originals[key]["file"]
        destination = DATASET / row["file"]

        mask_path = (
            DATASET
            / "occlusion"
            / "text_overlay"
            / (destination.stem + ".png")
        )

        with Image.open(source) as file:
            image = file.convert("RGB")

        result, occ, kwargs = text_overlay(
            image, source.stem
        )

        fraction = float(occ.mean())

        assert 0 < fraction < 1, (
            f"Invalid occlusion mask: {mask_path}"
        )

        assert result.size == image.size

        destination.parent.mkdir(
            parents=True, exist_ok=True
        )

        mask_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        result.save(destination, **kwargs)
        save_mask(occ, mask_path)

        coverage.append(fraction)

    print("\nFIX COMPLETE")
    print("Fixed images:", len(coverage))
    print("Min coverage:", min(coverage))
    print("Mean coverage:", np.mean(coverage))
    print("Max coverage:", max(coverage))


if __name__ == "__main__":
    main()
