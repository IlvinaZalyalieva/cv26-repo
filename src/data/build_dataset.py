"""Этап 5: сборка разметки, метаданных, сплитов и карточки данных.

Запуск: .venv/bin/python src/data/build_dataset.py
Результат:
  data/dataset/annotations.json  COCO-совместимая разметка (все варианты)
  data/dataset/metadata.csv      по одному базовому изображению в строке
  data/dataset/variants.csv      все файлы набора с цепочкой искажений
  data/dataset/splits.json       train/val/test + leave-one-generator-out
  data/dataset/stats.json        сводная статистика и контроль утечки
"""
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    AREA_STRATA, DIST, DISTORTIONS, DS, IMG_EDIT, IMG_REAL, MSK_EDIT, MSK_REAL,
    REPO, atomic_csv, dct_phash, load_mask, read_json, rng, write_json,
)

SPLIT_P = {"train": 0.6, "val": 0.2, "test": 0.2}


def polygon_of(mask: np.ndarray) -> tuple[list[float], list[int], float]:
    """Полигон, bbox и площадь по бинарной маске (COCO-совместимо)."""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return [], [0, 0, 0, 0], 0.0
    c = max(cnts, key=cv2.contourArea)
    ap = cv2.approxPolyDP(c, 1.2, True).reshape(-1, 2)
    if len(ap) < 3:
        ap = c.reshape(-1, 2)
    seg = [float(v) for p in ap for v in p]
    x, y, w, h = cv2.boundingRect(c)
    return seg, [int(x), int(y), int(w), int(h)], float(mask.sum())


def main() -> None:
    plan = read_json(DS / "plan.json")
    edits = {p.stem: read_json(p) for p in sorted((DS / "edits").glob("*.json"))}
    # низкоуровневая заметность правки (см. measure_difficulty.py), если посчитана
    diff_by_file = {}
    if (DS / "difficulty.csv").exists():
        for row in __import__("csv").DictReader(open(DS / "difficulty.csv", encoding="utf-8")):
            diff_by_file[row["file"]] = row
    src = {r["file"]: r for r in
           __import__("csv").DictReader(open(DS / "source.csv", encoding="utf-8"))}
    print(f"базовых изображений: {len(plan)}, протоколов правок: {len(edits)}")

    # ---- сплиты: по исходной фотографии, чтобы производные не расходились ----
    r = rng("split")
    ids = sorted(p["base_id"] for p in plan)
    r.shuffle(ids)
    n = len(ids)
    n_tr, n_va = int(n * SPLIT_P["train"]), int(n * SPLIT_P["val"])
    split_of = {}
    for i, bid in enumerate(ids):
        split_of[bid] = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
    gen_of = {p["base_id"]: p["generator"] for p in plan if p["role"] == "insert"}
    gen_of.update({p["base_id"]: p["generator"] for p in plan if p["role"] == "removal"})
    loo = {}
    for g in sorted(set(gen_of.values())):
        loo[g] = {
            "train": sorted(b for b in ids if gen_of[b] != g),
            "test": sorted(b for b in ids if gen_of[b] == g),
        }

    # ---- изображения и аннотации ----
    images, annotations, variants = [], [], []
    meta_rows = []
    dup_check: dict[str, list[str]] = defaultdict(list)
    next_ann = 1

    def add_variant(rel_path: Path, base_id: int, cls: str, variant: str, mask_path: Path | None):
        nonlocal next_ann
        im = cv2.imread(str(rel_path))
        if im is None:
            return
        H, W = im.shape[:2]
        img_id = len(images) + 1
        images.append({
            "id": img_id, "file_name": str(rel_path.relative_to(DS)),
            "width": W, "height": H, "base_id": base_id, "class": cls,
            "variant": variant, "split": split_of[base_id],
        })
        variants.append({
            "file": str(rel_path.relative_to(DS)), "base_id": base_id, "class": cls,
            "variant": variant, "chain": DISTORTIONS.get(variant, "θ = ∅ (без искажений)"),
            "split": split_of[base_id], "width": W, "height": H,
        })
        if mask_path and mask_path.exists():
            m = load_mask(mask_path)
            if m.any():
                seg, bbox, area = polygon_of(m)
                annotations.append({
                    "id": next_ann, "image_id": img_id, "category_id": 1,
                    "segmentation": [seg] if seg else [], "bbox": bbox,
                    "area": area, "iscrowd": 0,
                    "base_id": base_id, "variant": variant,
                    "generator": (edits.get(f"e_{base_id:012d}", {}).get("generator", "")),
                    "mask_strategy": (edits.get(f"e_{base_id:012d}", {}).get("mask_strategy", "")),
                })
                next_ann += 1
        dup_check[dct_phash(rel_path)].append((base_id, str(rel_path.relative_to(DS))))

    for p in plan:
        bid = p["base_id"]
        rp = IMG_REAL / f"r_{bid:012d}.jpg"
        add_variant(rp, bid, "real", "original", MSK_REAL / f"r_{bid:012d}.png")
        ep = IMG_EDIT / f"e_{bid:012d}.jpg"
        if ep.exists():
            add_variant(ep, bid, "edited", "original", MSK_EDIT / f"e_{bid:012d}.png")
        for mode in DISTORTIONS:
            add_variant(DIST / mode / "real" / rp.name, bid, "real", mode, None)
            if ep.exists():
                add_variant(DIST / mode / "edited" / ep.name, bid, "edited", mode, None)

        e = edits.get(f"e_{bid:012d}", {})
        mask = MSK_EDIT / f"e_{bid:012d}.png"
        area = float(load_mask(mask).mean()) if mask.exists() else 0.0
        stratum = next((f"{lo:.2f}-{hi:.2f}" for lo, hi in AREA_STRATA if lo <= area < hi),
                       "нет правки" if not e else "—")
        meta_rows.append({
            "base_id": bid, "real_file": f"images/real/r_{bid:012d}.jpg",
            "edited_file": f"images/edited/e_{bid:012d}.jpg" if e else "",
            "role": p["role"], "generator": p["generator"],
            "prompt": e.get("prompt", ""), "prompt_type": p["prompt_type"],
            "seed": e.get("seed", ""), "mask_strategy": p["mask_strategy"],
            "edit_area": round(area, 5), "area_stratum": stratum,
            "visibility": diff_by_file.get(f"e_{bid:012d}.jpg", {}).get("visibility", ""),
            "difficulty_stratum": diff_by_file.get(f"e_{bid:012d}.jpg", {}).get(
                "difficulty_stratum", ""),
            "obj_category": p["coco_category"], "obj_supercategory": p["coco_supercategory"],
            "source": src.get(f"r_{bid:012d}.jpg", {}).get("url", ""),
            "license": src.get(f"r_{bid:012d}.jpg", {}).get("license", ""),
            "split": split_of[bid], "phash": p.get("phash", ""),
        })

    write_json(DS / "annotations.json", {
        "info": {
            "description": "Частичные генеративные правки фотографий при искажениях канала распространения",
            "version": "1.0", "seed": 42, "base": "COCO val2017",
        },
        "licenses": [{"id": 1, "name": "см. metadata.csv (source, license)"}],
        "categories": [{"id": 1, "name": "synthetic_region", "supercategory": "edit"}],
        "images": images, "annotations": annotations,
    })
    atomic_csv(DS / "metadata.csv", meta_rows, list(meta_rows[0].keys()))
    atomic_csv(DS / "variants.csv", variants, list(variants[0].keys()))
    write_json(DS / "splits.json", {
        "by_base_photo": {k: sorted(b for b in ids if split_of[b] == k)
                          for k in ("train", "val", "test")},
        "leave_one_generator_out": loo,
        "note": "все производные одной исходной фотографии находятся в одной части",
    })

    # ---- контроль: утечка, дубли, покрытие ----
    leak = [b for b in ids if len({split_of[b]}) != 1]
    # дубли считаем только между разными исходными фотографиями: варианты
    # искажений одного кадра обязаны совпадать по перцептивному хешу
    dups = {h: f for h, f in dup_check.items() if len({b for b, _ in f}) > 1}
    edited_bases = {int(p.stem.split("_")[1]) for p in (DS / "edits").glob("e_*.json")}
    stats = {
        "files_total": len(variants),
        "base_real": sum(1 for v in variants if v["class"] == "real" and v["variant"] == "original"),
        "base_edited": sum(1 for v in variants if v["class"] == "edited" and v["variant"] == "original"),
        "variant_files": sum(1 for v in variants if v["variant"] != "original"),
        "images_real": sum(1 for v in variants if v["class"] == "real"),
        "images_edited": sum(1 for v in variants if v["class"] == "edited"),
        "base_photos": len(plan),
        "edited_base_photos": len(edited_bases),
        "rejected_edits": (len(read_json(DS / "rejected.json"))
                           if (DS / "rejected.json").exists() else 0),
        "annotations": len(annotations),
        "masks": len(list(MSK_REAL.glob("*.png"))) + len(list(MSK_EDIT.glob("*.png"))),
        "distortions": {m: sum(1 for v in variants if v["variant"] == m) for m in DISTORTIONS},
        "splits": dict(Counter(split_of.values())),
        "generators": dict(Counter(m["generator"] for m in meta_rows)),
        "roles": dict(Counter(m["role"] for m in meta_rows)),
        "mask_strategies": dict(Counter(m["mask_strategy"] for m in meta_rows)),
        "prompt_types": dict(Counter(m["prompt_type"] for m in meta_rows)),
        "obj_supercategories": dict(sorted(Counter(m["obj_supercategory"] for m in meta_rows).items())),
        "area_strata": dict(sorted(Counter(m["area_stratum"] for m in meta_rows).items())),
        "edit_area_mean": round(float(np.mean([m["edit_area"] for m in meta_rows if m["edit_area"]])), 5),
        "difficulty_strata": dict(sorted(Counter(
            m["difficulty_stratum"] for m in meta_rows if m["difficulty_stratum"]).items())),
        "lowlevel_cue": (read_json(REPO / "results" / "lowlevel_cue.json")
                         if (REPO / "results" / "lowlevel_cue.json").exists() else None),
        "phash_duplicate_groups": len(dups),
        "split_leakage": len(leak),
        "phash_algo": "DCT 32x32, низкочастотный блок 16x16",
    }
    write_json(DS / "stats.json", stats)
    print(__import__("json").dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
