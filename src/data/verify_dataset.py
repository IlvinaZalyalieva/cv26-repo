"""Проверка целостности собранного набора данных.

Сверяет фактические файлы с разметкой и метаданными: наличие маски и протокола
у каждой правки, полноту вариантов искажений, соответствие annotations.json,
отсутствие утечки между сплитами и «осиротевших» файлов.

Запуск: .venv/bin/python src/data/verify_dataset.py
Код возврата 1, если найдены расхождения.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DIST, DISTORTIONS, DS, IMG_EDIT, IMG_REAL, MSK_EDIT, MSK_REAL, read_json  # noqa: E402

OCC_MODES = {"text_overlay", "screenshot"}


def main() -> None:
    problems: list[str] = []
    real = {p.stem for p in IMG_REAL.glob("r_*.jpg")}
    edited = {p.stem for p in IMG_EDIT.glob("e_*.jpg")}
    base_ids = {int(s.split("_")[1]) for s in real | edited}
    print(f"подлинников: {len(real)}, правок: {len(edited)}")

    # 1. маски и протоколы
    for s in real:
        if not (MSK_REAL / f"{s}.png").exists():
            problems.append(f"нет маски подлинника: {s}")
    for s in edited:
        if not (MSK_EDIT / f"{s}.png").exists():
            problems.append(f"нет маски правки: {s}")
        if not (DS / "edits" / f"{s}.json").exists():
            problems.append(f"нет протокола правки: {s}")

    # 2. варианты искажений
    for mode in DISTORTIONS:
        for cls, names, src in (("real", real, IMG_REAL), ("edited", edited, IMG_EDIT)):
            got = {p.stem for p in (DIST / mode / cls).glob("*.jpg")}
            if got != names:
                problems.append(f"{mode}/{cls}: {len(got)} файлов, ожидалось {len(names)}")
        occ = {p.stem for p in (DS / "occlusion" / mode).glob("*.png")}
        if mode in OCC_MODES:
            if occ != real | edited:
                problems.append(f"occlusion/{mode}: {len(occ)} масок, ожидалось {len(real | edited)}")
        elif occ:
            problems.append(f"occlusion/{mode}: маски не должны создаваться")

    # 3. разметка COCO
    ann = read_json(DS / "annotations.json")
    ids = {im["id"] for im in ann["images"]}
    for a in ann["annotations"]:
        if a["image_id"] not in ids:
            problems.append(f"аннотация ссылается на отсутствующее изображение: {a['image_id']}")
    annotated = {im["file_name"] for im in ann["images"]
                 if im["class"] == "edited" and im["variant"] == "original"}
    if len(annotated) != len(edited):
        problems.append(f"в разметке {len(annotated)} правок, файлов {len(edited)}")
    for a in ann["annotations"]:
        if not a["segmentation"] or len(a["segmentation"][0]) < 6:
            problems.append(f"пустой полигон у аннотации {a['id']}")
    print(f"изображений в разметке: {len(ann['images'])}, аннотаций: {len(ann['annotations'])}")

    # 4. сплиты
    sp = read_json(DS / "splits.json")
    tr = set(sp["by_base_photo"]["train"])
    va = set(sp["by_base_photo"]["val"])
    te = set(sp["by_base_photo"]["test"])
    if tr & va or tr & te or va & te:
        problems.append("части сплитов пересекаются")
    if tr | va | te != base_ids:
        problems.append("сплиты не покрывают все базовые кадры")
    for g, d in sp["leave_one_generator_out"].items():
        if set(d["train"]) & set(d["test"]):
            problems.append(f"leave-one-generator-out ({g}): пересечение train и test")
    print(f"сплиты: train {len(tr)}, val {len(va)}, test {len(te)}; "
          f"схем leave-one-generator-out: {len(sp['leave_one_generator_out'])}")

    # 5. метаданные
    import csv
    meta = list(csv.DictReader(open(DS / "metadata.csv", encoding="utf-8")))
    variants = list(csv.DictReader(open(DS / "variants.csv", encoding="utf-8")))
    if len(meta) != len(real):
        problems.append(f"metadata.csv: {len(meta)} строк, подлинников {len(real)}")
    if len(variants) != len(ann["images"]):
        problems.append(f"variants.csv: {len(variants)} строк, в разметке {len(ann['images'])}")
    print(f"metadata.csv: {len(meta)} строк, variants.csv: {len(variants)} строк")

    # 6. осиротевшие файлы
    plan_ids = {p["base_id"] for p in read_json(DS / "plan.json")}
    orphan = base_ids - plan_ids
    if orphan:
        problems.append(f"файлы без записи в плане: {sorted(orphan)[:5]}")

    print()
    if problems:
        print(f"НАЙДЕНО РАСХОЖДЕНИЙ: {len(problems)}")
        for p in problems[:20]:
            print("  -", p)
        sys.exit(1)
    print("набор целостен: расхождений нет")


if __name__ == "__main__":
    main()
