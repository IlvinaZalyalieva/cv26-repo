
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = ROOT / "data" / "dataset"

# Каталог с исходниками и весами TruFor. По умолчанию ожидается на уровне
# репозитория (third_party/TruFor); можно переопределить переменной TRUFOR_DIR.
TRUFOR_DIR = Path(
    os.environ.get("TRUFOR_DIR", ROOT / "third_party" / "TruFor")
)

TRUFOR_SRC = TRUFOR_DIR / "src"

WEIGHTS_PATH = (
    TRUFOR_DIR / "weights" / "trufor.pth.tar"
)

RESULTS_DIR = ROOT / "results" / "trufor"

PREDICTIONS_DIR = RESULTS_DIR / "predictions"

PREDICTIONS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

sys.path.insert(0, str(TRUFOR_SRC))

from config import _C
from models.cmx.builder_np_conf import myEncoderDecoder


DEVICE = torch.device("cuda:0")

VARIANTS = [
    "original",
    "jpeg50",
    "resize05",
    "screenshot",
    "text_overlay"
]


def load_model():

    config = _C.clone()

    config.defrost()

    config.merge_from_file(
        str(TRUFOR_SRC / "trufor.yaml")
    )

    config.freeze()

    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False

    print("Loading TruFor...")

    checkpoint = torch.load(
        WEIGHTS_PATH,
        map_location="cpu",
        weights_only=False
    )

    model = myEncoderDecoder(cfg=config)

    model.load_state_dict(
        checkpoint["state_dict"]
    )

    del checkpoint

    model = model.to(DEVICE)

    model.eval()

    print("TruFor loaded")

    return model


def load_records():

    with open(
        DATASET_DIR / "variants.csv",
        encoding="utf-8-sig"
    ) as file:

        records = [
            row for row in csv.DictReader(file)
            if row["split"] in ["val", "test"]
            and row["variant"] in VARIANTS
        ]

    assert len(records) == 1980

    assert len({
        row["file"] for row in records
    }) == len(records)

    return records


def output_path(relative_path):

    return (
        PREDICTIONS_DIR
        / Path(relative_path).with_suffix(".npz")
    )


@torch.inference_mode()
def predict(model, path):

    with Image.open(path) as image:

        rgb = np.array(
            image.convert("RGB")
        )

    height, width = rgb.shape[:2]

    tensor = torch.tensor(
        rgb.transpose(2, 0, 1),
        dtype=torch.float32
    ) / 256.0

    tensor = (
        tensor.unsqueeze(0)
        .to(DEVICE)
    )

    pred, conf, det, npp = model(tensor)

    score_map = (
        F.softmax(pred, dim=1)[0, 1]
        .cpu()
        .numpy()
    )

    confidence = (
        torch.sigmoid(conf)[0, 0]
        .cpu()
        .numpy()
    )

    score = torch.sigmoid(det).item()

    assert score_map.shape == (height, width)

    assert confidence.shape == (height, width)

    assert np.isfinite(score_map).all()

    assert np.isfinite(confidence).all()

    assert np.isfinite(score)

    return {
        "map": score_map.astype(np.float32),
        "conf": confidence.astype(np.float32),
        "score": np.float32(score),
        "imgsize": np.array([height, width])
    }


def main():

    start = time.time()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    print("GPU:", torch.cuda.get_device_name(0))

    records = load_records()

    print("Total images:", len(records))

    model = load_model()

    completed = 0
    skipped = 0
    errors = []

    for row in tqdm(
        records,
        desc="TruFor inference"
    ):

        relative_path = row["file"]

        source = DATASET_DIR / relative_path

        destination = output_path(
            relative_path
        )

        if destination.exists():

            skipped += 1

            continue

        try:

            result = predict(
                model,
                source
            )

            destination.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            temporary = destination.with_suffix(
                ".tmp.npz"
            )

            np.savez_compressed(
                temporary,
                **result
            )

            temporary.replace(destination)

            completed += 1

        except Exception as error:

            errors.append({
                "file": relative_path,
                "error": str(error)
            })

            tqdm.write(
                f"ERROR: {relative_path}: {error}"
            )

            if isinstance(
                error,
                torch.cuda.OutOfMemoryError
            ):
                torch.cuda.empty_cache()

    missing = [
        row["file"]
        for row in records
        if not output_path(row["file"]).exists()
    ]

    elapsed = (time.time() - start) / 60

    summary = {
        "expected": len(records),
        "completed_this_run": completed,
        "skipped_existing": skipped,
        "total_saved": len(records) - len(missing),
        "missing": len(missing),
        "errors": len(errors),
        "minutes": elapsed,
        "peak_gpu_gb": (
            torch.cuda.max_memory_allocated()
            / 1024 ** 3
        )
    }

    with open(
        RESULTS_DIR / "extraction_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=2)

    with open(
        RESULTS_DIR / "errors.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(errors, file, indent=2)

    with open(
        RESULTS_DIR / "missing.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(missing, file, indent=2)

    print(json.dumps(summary, indent=2))

    if missing:
        raise RuntimeError(
            f"{len(missing)} predictions missing"
        )

    print("\nTRUFOR EXTRACTION COMPLETE")


if __name__ == "__main__":
    main()
