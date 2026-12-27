"""Общие константы и утилиты для сборки набора данных.

Набор: «Обнаружение и локализация частичных генеративных правок изображений».
Соглашения:
  * все пути считаются от корня репозитория (article/);
  * фиксированное зерно SEED = 42 для отбора, масок, генерации и сплитов;
  * разрешение: длинная сторона 512 px, обе стороны кратны 8.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image

SEED = 42
LONG_SIDE = 512
MULT = 8

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data"
RAW = DATA / "raw"
DS = DATA / "dataset"
WEIGHTS = REPO / "weights"

COCO_IMG_DIR = RAW / "val2017" / "val2017"
COCO_INST = RAW / "annotations_val" / "instances_val2017.json"
COCO_CAP = RAW / "annotations_val" / "captions_val2017.json"

N_REAL = 500            # базовых подлинных изображений
N_EDIT = 500            # изображений с правками (та же база)
N_REMOVAL = 250         # из них: удаление объекта (LaMa)
N_INSERT = 250          # из них: добавление объекта (Stable Diffusion 1.5 / 2)

IMG_REAL = DS / "images" / "real"
IMG_EDIT = DS / "images" / "edited"
MSK_REAL = DS / "masks" / "real"
MSK_EDIT = DS / "masks" / "edited"
DIST = DS / "distortions"

# Цепочки искажений канала распространения (θ = ∅ — исходный файл).
# Все режимы сохраняют разрешение и геометрию кадра, поэтому маска остаётся
# валидной для всех вариантов и для всех методов.
DISTORTIONS = {
    "jpeg50": "JPEG-сжатие (с англ. Joint Photographic Experts Group) с качеством 50",
    "resize05": "ресайз 0.5x с возвратом к исходному размеру",
    "screenshot": "имитация скриншота (масштаб 0.95, светлая рамка, повторное JPEG-сжатие с качеством 80)",
    "text_overlay": "наложение текста-водяного знака",
}

# Площади правки (доли кадра) — страты для анализа по формуле (2) статьи.
AREA_STRATA = [(0.01, 0.05), (0.05, 0.15), (0.15, 0.40)]


def ensure_dirs() -> None:
    for p in (IMG_REAL, IMG_EDIT, MSK_REAL, MSK_EDIT, DIST):
        p.mkdir(parents=True, exist_ok=True)


def rng(tag: str) -> random.Random:
    """Детерминированный ГПСЧ, привязанный к строковому тегу."""
    h = hashlib.sha256(f"{SEED}:{tag}".encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def np_rng(tag: str) -> np.random.Generator:
    h = hashlib.sha256(f"{SEED}:{tag}".encode()).hexdigest()
    return np.random.default_rng(int(h[:16], 16))


def scale_to_long_side(w: int, h: int, long_side: int = LONG_SIDE) -> tuple[int, int]:
    """Масштабирует так, чтобы длинная сторона стала long_side, обе кратны MULT."""
    s = long_side / max(w, h)
    nw = max(MULT, int(round(w * s / MULT)) * MULT)
    nh = max(MULT, int(round(h * s / MULT)) * MULT)
    return nw, nh


def load_scaled(path: Path, long_side: int = LONG_SIDE) -> tuple[Image.Image, tuple[int, int]]:
    """Читает изображение и приводит его к рабочему разрешению (LANCZOS)."""
    im = Image.open(path).convert("RGB")
    nw, nh = scale_to_long_side(*im.size, long_side)
    return im.resize((nw, nh), Image.LANCZOS), im.size


def save_mask(mask: np.ndarray, path: Path) -> None:
    """Сохраняет бинарную маску как 1-битный PNG."""
    Image.fromarray((mask > 0).astype(np.uint8) * 255, mode="L").convert("1").save(
        path, optimize=True
    )


def load_mask(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("L")) > 127


def area_fraction(mask: np.ndarray) -> float:
    return float(mask.mean())


def dct_phash(path: Path, size: int = 16) -> str:
    """Перцептивный хеш (DCT, без внешних зависимостей) — для контроля дублей."""
    im = Image.open(path).convert("L").resize((32, 32), Image.LANCZOS)
    a = np.asarray(im, dtype=np.float32)
    d = np.fft.rfft2(a)[: size, :size]  # низкочастотный блок
    v = np.abs(d).ravel()[1:]
    bits = (v > np.median(v)).astype(np.uint8)
    return "".join(f"{int(''.join(map(str, bits[i:i + 4])), 2):x}" for i in range(0, 256, 4))


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def read_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def atomic_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    import csv

    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    os.replace(tmp, path)
