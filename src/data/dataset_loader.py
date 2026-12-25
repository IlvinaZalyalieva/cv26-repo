
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader


# Путь к корневой папке проекта
ROOT = Path(__file__).resolve().parents[2]

# Путь к датасету
DATASET_PATH = ROOT / "data" / "dataset"


class EditDataset(Dataset):

    def __init__(self, split="train", image_size=224):

        self.root = DATASET_PATH
        self.image_size = image_size
        self.samples = []

        # Читаем метаданные
        with open(
            self.root / "variants.csv",
            encoding="utf-8-sig"
        ) as file:

            reader = csv.DictReader(file)

            for row in reader:

                # Пока работаем без искажений
                if row["variant"] != "original":
                    continue

                # Выбираем train, val или test
                if row["split"] != split:
                    continue

                self.samples.append(row)

        if not self.samples:
            raise ValueError(f"Empty split: {split}")

        print(f"{split}: {len(self.samples)} images")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        row = self.samples[index]

        image_path = self.root / row["file"]
        image_class = row["class"]

        # 0 — подлинное изображение
        # 1 — изображение с правкой
        label = int(image_class == "edited")

        # Загружаем изображение
        with Image.open(image_path) as file:
            image = file.convert("RGB")

        original_size = image.size

        # Находим соответствующую маску
        mask_path = (
            self.root
            / "masks"
            / image_class
            / (image_path.stem + ".png")
        )

        with Image.open(mask_path) as file:
            mask = file.convert("L")

        # Проверяем размеры изображения и маски
        if mask.size != original_size:
            raise ValueError(
                f"Mask size mismatch: {mask_path}"
            )

        # Изменяем размер изображения
        image = image.resize(
            (self.image_size, self.image_size),
            Image.Resampling.BICUBIC
        )

        # Изменяем размер маски
        mask = mask.resize(
            (self.image_size, self.image_size),
            Image.Resampling.NEAREST
        )

        # Преобразуем изображение в тензор
        image = np.array(image, dtype=np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1)

        # Преобразуем маску в бинарный тензор
        mask = np.array(mask) > 127
        mask = torch.from_numpy(
            mask.astype(np.float32)
        ).unsqueeze(0)

        return {
            "image": image,
            "mask": mask,
            "label": torch.tensor(
                label, dtype=torch.float32
            ),
            "path": str(image_path),
            "base_id": int(row["base_id"])
        }


if __name__ == "__main__":

    print("Checking dataset...")
    print("Dataset path:", DATASET_PATH)

    # Создаём три выборки
    datasets = {
        split: EditDataset(split=split)
        for split in ("train", "val", "test")
    }

    # Проверяем отсутствие утечки данных
    ids = {
        split: {int(r["base_id"]) for r in ds.samples}
        for split, ds in datasets.items()
    }

    assert not ids["train"] & ids["val"]
    assert not ids["train"] & ids["test"]
    assert not ids["val"] & ids["test"]

    # Сверяем разбиение с исходным splits.json
    with open(
        DATASET_PATH / "splits.json",
        encoding="utf-8"
    ) as file:
        expected = json.load(file)["by_base_photo"]

    for split in datasets:
        assert ids[split] == set(expected[split])

    print("Split leakage check: OK")

    # Проверяем изображения и маски
    for split, dataset in datasets.items():

        real_count = 0
        edited_count = 0

        for i in range(len(dataset)):

            sample = dataset[i]

            assert sample["image"].shape == (3, 224, 224)
            assert sample["mask"].shape == (1, 224, 224)

            if sample["label"].item() == 0:

                assert sample["mask"].sum().item() == 0
                real_count += 1

            else:

                assert sample["mask"].sum().item() > 0
                edited_count += 1

        print(
            f"{split}: validation OK | "
            f"real={real_count}, edited={edited_count}"
        )

    # Проверяем формирование батча
    loader = DataLoader(
        datasets["train"],
        batch_size=4,
        shuffle=True,
        num_workers=0
    )

    batch = next(iter(loader))

    print("Image shape:", batch["image"].shape)
    print("Mask shape:", batch["mask"].shape)
    print("Labels:", batch["label"])

    print("DATASET OK")
