
from pathlib import Path

import pandas as pd
from torch.utils.data import Dataset

from data.dataset_loader import EditDataset


ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = ROOT / "data" / "dataset"

GENERATORS = ["lama", "sd15", "sd2"]


class LOGODataset(Dataset):

    def __init__(
        self,
        split,
        excluded_generator,
        image_size=224
    ):

        assert split in ["train", "val", "test"]
        assert excluded_generator in GENERATORS

        self.dataset = EditDataset(
            split=split,
            image_size=image_size
        )

        metadata = pd.read_csv(
            DATASET_DIR / "metadata.csv"
        )

        variants = pd.read_csv(
            DATASET_DIR / "variants.csv"
        )

        metadata["base_id"] = (
            metadata["base_id"].astype(int)
        )

        variants["base_id"] = (
            variants["base_id"].astype(int)
        )

        assert metadata["base_id"].is_unique

        excluded_ids = set(
            metadata.loc[
                metadata["generator"]
                == excluded_generator,
                "base_id"
            ]
        )

        existing_edits = set(
            variants.loc[
                (variants["variant"] == "original")
                & (variants["class"] == "edited")
                & (variants["split"] == split),
                "base_id"
            ]
        )

        self.indices = []
        self.base_ids = set()

        real_count = 0
        edited_count = 0

        for index in range(len(self.dataset)):

            sample = self.dataset[index]

            base_id = int(sample["base_id"])
            label = int(sample["label"])

            if split == "test":

                include = (
                    base_id in excluded_ids
                    and base_id in existing_edits
                )

            else:

                include = (
                    base_id not in excluded_ids
                )

            if not include:
                continue

            self.indices.append(index)
            self.base_ids.add(base_id)

            if label == 0:
                real_count += 1
            else:
                edited_count += 1

        assert real_count > 0
        assert edited_count > 0

        if split == "test":
            assert real_count == edited_count
            assert self.base_ids <= excluded_ids
        else:
            assert not (
                self.base_ids & excluded_ids
            )

        print(
            f"{excluded_generator} | {split}: "
            f"{len(self.indices)} images | "
            f"real={real_count}, "
            f"edited={edited_count}"
        )

    def __len__(self):

        return len(self.indices)

    def __getitem__(self, index):

        return self.dataset[
            self.indices[index]
        ]


if __name__ == "__main__":

    for generator in GENERATORS:

        print(f"\nExcluded: {generator}")

        train = LOGODataset(
            "train", generator
        )

        val = LOGODataset(
            "val", generator
        )

        test = LOGODataset(
            "test", generator
        )

        assert not (
            train.base_ids & val.base_ids
        )

        assert not (
            train.base_ids & test.base_ids
        )

        assert not (
            val.base_ids & test.base_ids
        )

    print("\nLOGO DATASETS OK")
