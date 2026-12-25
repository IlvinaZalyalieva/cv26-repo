"""Этап 1–3: отбор подлинных изображений COCO val2017, рабочие разрешения,
маски четырёх стратегий и план правок.

Запуск:  .venv/bin/python src/data/prepare.py
Результат:
  data/dataset/images/real/*.jpg      подлинные кадры (класс y = 0)
  data/dataset/masks/real/*.png       пустые маски (см. карточку данных)
  data/dataset/plan.json              план правок: маска, генератор, подсказка
  data/dataset/source.csv             происхождение и лицензия каждого файла

Отбор стратифицирован по суперкатегории и категории объекта правки; внутри
каждой страты порядок задаётся хешем идентификатора COCO (воспроизводимо).
"""
from __future__ import annotations

import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    AREA_STRATA, COCO_CAP, COCO_IMG_DIR, COCO_INST, DS, IMG_REAL, MSK_REAL,
    N_INSERT, N_REAL, N_REMOVAL, atomic_csv, dct_phash, ensure_dirs,
    load_scaled, read_json, rng, save_mask, write_json,
)

CAP_SUPER = 80      # не более изображений на суперкатегорию объекта правки
CAP_CAT = 30        # не более изображений на категорию объекта правки
MIN_OBJ, MAX_OBJ = 0.01, 0.40
MARGIN = 0.02       # объект не должен прилипать к границе кадра
MIN_SIDE = 6        # минимальная сторона bbox объекта после масштабирования, px


def poly_points(seg, sx: float, sy: float) -> list[tuple[float, float]]:
    """seg — список полигонов COCO ([[x1,y1,x2,y2,...]]); берём первый."""
    poly = seg[0]
    return [(x * sx, y * sy) for x, y in zip(poly[0::2], poly[1::2])]


def rasterize(pts, W: int, H: int) -> np.ndarray:
    m = Image.new("L", (W, H), 0)
    ImageDraw.Draw(m).polygon(pts, fill=255)
    return np.array(m) > 127


def main() -> None:
    ensure_dirs()
    coco = read_json(COCO_INST)
    cats = {c["id"]: c for c in coco["categories"]}
    info = {im["id"]: im for im in coco["images"]}

    per_img: dict[int, list[dict]] = defaultdict(list)
    for a in coco["annotations"]:
        seg = a.get("segmentation")
        if a.get("iscrowd") or not isinstance(seg, list) or len(seg) != 1:
            continue
        if not seg[0] or len(seg[0]) < 6:
            continue
        per_img[a["image_id"]].append(a)

    # ---- кандидаты: объект целиком внутри кадра, площадь в допустимых границах ----
    cand = []
    for iid, anns in per_img.items():
        im = info[iid]
        W, H = im["width"], im["height"]
        if min(W, H) < 240:
            continue
        best = None
        for a in anns:
            x, y, w, h = a["bbox"]
            if x < MARGIN * W or y < MARGIN * H or x + w > (1 - MARGIN) * W or y + h > (1 - MARGIN) * H:
                continue
            f = (w * h) / (W * H)
            if not (MIN_OBJ <= f <= MAX_OBJ):
                continue
            if best is None or f > best[2]:
                best = (iid, a, f)
        if best:
            cand.append(best)
    order = sorted(cand, key=lambda t: hashlib.sha256(f"42:{t[0]}".encode()).hexdigest())
    print(f"кандидатов: {len(order)}")

    # ---- проход 1: сохранение подлинников и масок, пока не набрано N_REAL ----
    used_super, used_cat, accepted, source_rows = Counter(), Counter(), [], []
    for iid, a, _f in order:
        if len(accepted) >= N_REAL:
            break
        c = cats[a["category_id"]]
        if used_super[c["supercategory"]] >= CAP_SUPER or used_cat[c["name"]] >= CAP_CAT:
            continue
        im_info = info[iid]
        img, _ = load_scaled(COCO_IMG_DIR / im_info["file_name"])
        W, H = img.size
        sx, sy = W / im_info["width"], H / im_info["height"]
        pts = poly_points(a["segmentation"], sx, sy)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        if min(max(xs) - min(xs), max(ys) - min(ys)) < MIN_SIDE:
            continue
        obj_mask = rasterize(pts, W, H)
        area = float(obj_mask.mean())
        if area < 0.01 or area > 0.45:
            continue

        used_super[c["supercategory"]] += 1
        used_cat[c["name"]] += 1
        name = f"r_{iid:012d}"
        img.save(IMG_REAL / f"{name}.jpg", quality=92, subsampling=0, optimize=True)
        save_mask(np.zeros((H, W), bool), MSK_REAL / f"{name}.png")
        accepted.append({
            "base_id": iid,
            "file_name": im_info["file_name"],
            "width": W,
            "height": H,
            "coco_category": c["name"],
            "coco_supercategory": c["supercategory"],
            "object_area": round(area, 5),
            "object_polygon": [[round(x, 2), round(y, 2)] for x, y in pts],
        })
        source_rows.append({
            "file": f"{name}.jpg",
            "dataset": "COCO val2017",
            "url": f"http://images.cocodataset.org/val2017/{im_info['file_name']}",
            "license": "COCO val2017 (Flickr, исходная лицензия снимка); аннотации CC BY 4.0",
            "original_width": im_info["width"],
            "original_height": im_info["height"],
        })
    print(f"сохранено подлинников: {len(accepted)}")

    # ---- распределение ролей: N_REMOVAL удалений, остальные — вставки ----
    def stratum(f: float) -> int:
        for si, (lo, hi) in enumerate(AREA_STRATA):
            if lo <= f < hi:
                return si
        return -1

    by_stratum: dict[int, list] = defaultdict(list)
    for e in sorted(accepted, key=lambda e: e["object_area"]):
        by_stratum[stratum(e["object_area"])].append(e)
    quota = {0: 60, 1: 110, 2: 80}
    removal_ids: list[int] = []
    for si, q in quota.items():
        removal_ids += [e["base_id"] for e in by_stratum[si][:q]]
    for e in sorted(accepted, key=lambda e: e["object_area"]):
        if len(removal_ids) >= N_REMOVAL:
            break
        if e["base_id"] not in removal_ids:
            removal_ids.append(e["base_id"])
    removal_ids = removal_ids[:N_REMOVAL]
    removal_set = set(removal_ids)
    print(f"правки «удаление объекта»: {len(removal_ids)}")

    insert_pool = [e for e in accepted if e["base_id"] not in removal_set]
    gen_cycle = ["sd15", "sd2"] * (len(insert_pool) // 2 + 1)
    strat_cycle = ["rect", "stroke"] * (len(insert_pool) // 2 + 1)
    prompt_cycle = ["scene_caption", "foreign_object"] * (len(insert_pool) // 2 + 1)

    # ---- подсказки ----
    caps = read_json(COCO_CAP) if COCO_CAP.exists() else {"annotations": []}
    cap_by_img: dict[int, list[str]] = defaultdict(list)
    for c in caps["annotations"]:
        cap_by_img[c["image_id"]].append(c["caption"])
    present = {e["coco_category"] for e in accepted}
    foreign = sorted({c["name"] for c in coco["categories"] if c["name"] not in present})
    r = rng("prompts")

    plan = []
    for e in accepted:
        e["phash"] = dct_phash(IMG_REAL / f"r_{e['base_id']:012d}.jpg")
        if e["base_id"] in removal_set:
            e.update(role="removal", generator="lama", mask_strategy="object",
                     prompt="", prompt_type="none")
        else:
            j = insert_pool.index(e)
            e.update(role="insert", generator=gen_cycle[j], mask_strategy=strat_cycle[j],
                     prompt_type=prompt_cycle[j])
            if e["prompt_type"] == "scene_caption":
                cs = cap_by_img.get(e["base_id"], [])
                e["prompt"] = r.choice(cs).strip().rstrip(".").lower() if cs else "a photograph"
            else:
                e["prompt"] = "a " + r.choice(foreign)
        plan.append(e)

    write_json(DS / "plan.json", plan)
    atomic_csv(DS / "source.csv", source_rows,
               ["file", "dataset", "url", "license", "original_width", "original_height"])
    print(f"план сохранён: {DS / 'plan.json'} ({len(plan)} записей)")
    print("суперкатегории:", dict(sorted(Counter(p["coco_supercategory"] for p in plan).items())))
    print("роли:", dict(Counter(p["role"] for p in plan)))
    print("генераторы:", dict(Counter(p["generator"] for p in plan)))
    print("страты площади:", dict(sorted(Counter(stratum(p["object_area"]) for p in plan).items())))


if __name__ == "__main__":
    main()
