
import csv
from pathlib import Path

import numpy as np
import torch

from PIL import Image
from torch.utils.data import Dataset


ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = ROOT / "data" / "dataset"


VARIANTS = [
    "original",
    "jpeg50",
    "resize05",
    "screenshot",
    "text_overlay"
]


class DistortedDataset(Dataset):

    def __init__(
        self,
        split="test",
        variant="original",
        image_size=224
    ):

        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant: {variant}")

        self.root = DATASET_PATH
        self.image_size = image_size
        self.variant = variant
        self.samples = []

        with open(
            self.root / "variants.csv",
            encoding="utf-8-sig"
        ) as file:

            reader = csv.DictReader(file)

            for row in reader:

                if row["split"] != split:
                    continue

                if row["variant"] != variant:
                    continue

                self.samples.append(row)

        if not self.samples:
            raise ValueError(
                f"Empty dataset: {split}, {variant}"
            )

        print(
            f"{split} | {variant}: "
            f"{len(self.samples)} images"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        row = self.samples[index]

        image_path = self.root / row["file"]
        image_class = row["class"]

        label = int(image_class == "edited")

        # Загружаем изображение
        with Image.open(image_path) as file:
            image = file.convert("RGB")

        W, H = image.size

        # Исходная маска генеративной правки
        mask_path = (
            self.root
            / "masks"
            / image_class
            / (image_path.stem + ".png")
        )

        with Image.open(mask_path) as file:
            mask = file.convert("L")

        if mask.size != image.size:
            raise ValueError(
                f"Mask size mismatch: {mask_path}"
            )

        # Корректируем геометрию маски скриншота
        if self.variant == "screenshot":

            s = 0.95

            new_w = max(8, int(W * s))
            new_h = max(8, int(H * s))

            small_mask = mask.resize(
                (new_w, new_h),
                Image.Resampling.NEAREST
            )

            # Вне вставленной области остаётся
            # исходное изображение
            corrected_mask = mask.copy()

            corrected_mask.paste(
                small_mask,
                (
                    (W - new_w) // 2,
                    (H - new_h) // 2
                )
            )

            mask = corrected_mask

        # По умолчанию все пиксели доступны
        occlusion = Image.new("L", (W, H), 0)

        # Загружаем маску перекрытия
        if self.variant in (
            "screenshot",
            "text_overlay"
        ):

            occ_path = (
                self.root
                / "occlusion"
                / self.variant
                / (image_path.stem + ".png")
            )

            if not occ_path.exists():
                raise FileNotFoundError(occ_path)

            with Image.open(occ_path) as file:
                occlusion = file.convert("L")

            if occlusion.size != image.size:
                raise ValueError(
                    f"Occlusion size mismatch: {occ_path}"
                )

        # Приводим изображение и маски
        # к размеру входа CLIP
        size = (
            self.image_size,
            self.image_size
        )

        image = image.resize(
            size,
            Image.Resampling.BICUBIC
        )

        mask = mask.resize(
            size,
            Image.Resampling.NEAREST
        )

        occlusion = occlusion.resize(
            size,
            Image.Resampling.NEAREST
        )

        # Преобразуем в тензоры
        image = np.array(
            image,
            dtype=np.float32
        ) / 255.0

        image = torch.from_numpy(
            image
        ).permute(2, 0, 1)

        mask = np.array(mask) > 127

        mask = torch.from_numpy(
            mask.astype(np.float32)
        ).unsqueeze(0)

        occlusion = np.array(occlusion) > 127

        # True — пиксель участвует в оценке
        valid = torch.from_numpy(
            ~occlusion
        ).unsqueeze(0)

        if not valid.any():
            raise ValueError(
                f"No valid pixels: {image_path}"
            )

        return {
            "image": image,
            "mask": mask,
            "valid": valid,
            "label": torch.tensor(
                label,
                dtype=torch.float32
            ),
            "path": str(image_path),
            "base_id": int(row["base_id"]),
            "variant": self.variant
        }


if __name__ == "__main__":

    print("Checking distorted datasets...")

    for split in ("val", "test"):

        reference = None

        for variant in VARIANTS:

            dataset = DistortedDataset(
                split=split,
                variant=variant
            )

            keys = [
                (r["base_id"], r["class"])
                for r in dataset.samples
            ]

            assert len(keys) == len(set(keys))

            if reference is None:
                reference = set(keys)
            else:
                assert set(keys) == reference

            coverage = []
            invisible_edits = 0

            for i in range(len(dataset)):

                sample = dataset[i]

                assert sample["image"].shape == (
                    3, 224, 224
                )

                assert sample["mask"].shape == (
                    1, 224, 224
                )

                assert sample["valid"].shape == (
                    1, 224, 224
                )

                coverage.append(
                    1 - sample["valid"].float().mean().item()
                )

                if sample["label"].item() == 0:
                    assert sample["mask"].sum() == 0

                else:
                    visible = (
                        (sample["mask"] > 0.5)
                        & sample["valid"]
                    )

                    if not visible.any():
                        invisible_edits += 1

            print(
                f"OK | mean occlusion: "
                f"{np.mean(coverage):.4f} | "
                f"invisible edits: {invisible_edits}"
            )

    print("\nALL DISTORTED DATASETS OK")
