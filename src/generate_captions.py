
import csv
import json
import time
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from models.qwen_caption import QwenCaptioner


ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = ROOT / "data" / "dataset"

RESULTS_DIR = ROOT / "results" / "crossmodal"

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_PATH = RESULTS_DIR / "captions.jsonl"

VARIANTS = {
    "original",
    "jpeg50",
    "resize05",
    "screenshot",
    "text_overlay"
}


def main():

    # Читаем список изображений
    with open(
        DATASET_DIR / "variants.csv",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        rows = [
            row
            for row in csv.DictReader(file)
            if row["variant"] in VARIANTS
        ]

    print("Total images:", len(rows))

    # Проверяем уже обработанные изображения.
    # Это позволяет продолжить после остановки.
    completed = set()

    if OUTPUT_PATH.exists():

        with open(
            OUTPUT_PATH,
            encoding="utf-8"
        ) as file:

            for line in file:

                if line.strip():

                    record = json.loads(line)

                    completed.add(record["file"])

    pending = [
        row for row in rows
        if row["file"] not in completed
    ]

    print("Already completed:", len(completed))
    print("Remaining:", len(pending))

    if not pending:

        print("ALL CAPTIONS COMPLETE")
        return

    captioner = QwenCaptioner()

    start_time = time.time()

    with open(
        OUTPUT_PATH,
        "a",
        encoding="utf-8"
    ) as output:

        for row in tqdm(
            pending,
            desc="Generating captions"
        ):

            image_path = DATASET_DIR / row["file"]

            with Image.open(image_path) as image:

                caption = captioner.generate_caption(
                    image.convert("RGB")
                )

            if not caption.strip():

                raise RuntimeError(
                    f"Empty caption: {image_path}"
                )

            record = {
                "file": row["file"],
                "base_id": row["base_id"],
                "split": row["split"],
                "variant": row["variant"],
                "caption": caption
            }

            output.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

            output.flush()

    elapsed = time.time() - start_time

    print("\nALL CAPTIONS COMPLETE")

    print(
        f"Time: {elapsed / 60:.2f} min"
    )

    print("Results:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
