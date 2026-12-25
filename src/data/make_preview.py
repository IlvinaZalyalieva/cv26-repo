"""Рисунок-превью набора данных для статьи.

Строки: подлинный кадр → правка (удаление объекта / вставка объекта) → маска
правки; отдельная строка — варианты искажений одного кадра.

Запуск: .venv/bin/python src/data/make_preview.py
Результат: figures/dataset_preview.png, figures/distortion_grid.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DIST, DISTORTIONS, DS, IMG_EDIT, IMG_REAL, REPO, read_json  # noqa: E402

FIG = REPO / "figures"
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
CELL = (300, 225)


def font(sz: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(FONT, sz)
    except Exception:  # noqa: BLE001
        return ImageFont.load_default()


def load(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB").resize(CELL, Image.LANCZOS)


def masked(im: Image.Image, mask: np.ndarray, alpha: float = 0.55) -> Image.Image:
    a = np.asarray(im).astype(np.float32)
    m = mask
    a[m] = (1 - alpha) * a[m] + alpha * np.array([235, 40, 40], np.float32)
    return Image.fromarray(a.astype(np.uint8))


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    edits = {p.stem: read_json(p) for p in sorted((DS / "edits").glob("*.json"))}
    # признаки заметности считает measure_difficulty.py: в протоколах правок,
    # созданных до введения контроля качества, этих полей нет
    for row in __import__("csv").DictReader(open(DS / "difficulty.csv", encoding="utf-8")):
        k = row["file"].replace(".jpg", "")
        if k in edits:
            edits[k].setdefault("lap_ratio", float(row["lap_ratio"]))
            edits[k].setdefault("seam", float(row["seam"]))

    def pick(role: str, n: int) -> list[str]:
        """Показательные примеры: заметная правка с чистым стыком заливки."""
        def ok(v: dict) -> bool:
            if v.get("mask_area", 0) < 0.06 or v.get("mean_abs_change_in_mask", 0) < 45:
                return False
            if role == "removal":
                return v.get("seam", 1) <= 0.18 and v.get("lap_ratio", 0) >= 0.30
            return 0.30 <= v.get("lap_ratio", 0) <= 4.0

        cand = [k for k, v in edits.items() if v["role"] == role and ok(v)]
        if role == "removal":
            # для удалений важнее всего чистота стыка, а не размер области
            cand.sort(key=lambda k: (edits[k].get("seam", 1), -edits[k]["mask_area"]))
        else:
            cand.sort(key=lambda k: (-edits[k]["mask_area"], edits[k].get("seam", 0)))
        return cand[:n]

    rem, ins = pick("removal", 2), pick("insert", 2)
    print("примеры для рисунка:", rem, ins)

    rows = []
    labels = []
    for keys, title in ((rem, "удаление объекта (LaMa)"),
                        (ins, "вставка объекта (диффузионный inpainting)")):
        for k in keys:
            bid = int(k.split("_")[1])
            r = IMG_REAL / f"r_{bid:012d}.jpg"
            e = IMG_EDIT / f"e_{bid:012d}.jpg"
            if not e.exists():
                continue
            m = np.array(Image.open(DS / "masks" / "edited" / f"{k}.png").convert("L")) > 127
            m = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize(CELL)) > 127
            rows.append([load(r), load(e), masked(load(e), m)])
            labels.append(f"{title}: {edits[k]['obj_category']}")

    pad, hdr = 6, 22
    W = 3 * CELL[0] + 4 * pad
    H = len(rows) * (CELL[1] + hdr + pad) + pad
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    f = font(15)
    for i, (row, lab) in enumerate(zip(rows, labels)):
        y = pad + i * (CELL[1] + hdr + pad)
        d.text((pad, y + 3), lab, font=f, fill=(0, 0, 0))
        for j, im in enumerate(row):
            canvas.paste(im, (pad + j * (CELL[0] + pad), y + hdr))
    canvas.save(FIG / "dataset_preview.png")
    print("сохранено:", FIG / "dataset_preview.png")

    # сетка искажений одного кадра с правкой
    if ins:
        bid = int(ins[0].split("_")[1])
        cells = [("без искажений", IMG_EDIT / f"e_{bid:012d}.jpg")]
        for mode in DISTORTIONS:
            p = DIST / mode / "edited" / f"e_{bid:012d}.jpg"
            if p.exists():
                cells.append((mode, p))
        cols = len(cells)
        W2 = cols * CELL[0] + (cols + 1) * pad
        H2 = CELL[1] + hdr + 2 * pad
        c2 = Image.new("RGB", (W2, H2), (255, 255, 255))
        d2 = ImageDraw.Draw(c2)
        for j, (name, p) in enumerate(cells):
            x = pad + j * (CELL[0] + pad)
            d2.text((x, pad + 3), name, font=font(14), fill=(0, 0, 0))
            c2.paste(load(p), (x, pad + hdr))
        c2.save(FIG / "distortion_grid.png")
        print("сохранено:", FIG / "distortion_grid.png")


if __name__ == "__main__":
    main()
