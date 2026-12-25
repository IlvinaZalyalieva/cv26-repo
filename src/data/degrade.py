"""Этап 4: цепочки искажений канала распространения.

  jpeg50       — JPEG, q = 50 (4:2:0)
  resize05     — ресайз 0.5x и возврат к исходному размеру (LANCZOS)
  screenshot   — масштаб 0.98, светлая рамка, повторное сжатие q = 80
  text_overlay — наложение текста-водяного знака (маска перекрытия сохраняется)

Все режимы сохраняют разрешение и геометрию кадра, поэтому маска правки остаётся
валидной; для text_overlay дополнительно пишется маска перекрытых пикселей —
по статье они исключаются из оценки локализации.

Запуск: .venv/bin/python src/data/degrade.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    DIST, DISTORTIONS, DS, IMG_EDIT, IMG_REAL, np_rng, save_mask,
)

TEXTS = [
    "© example-photo.ru", "SAMPLE", "photo by A. Ivanov", "t.me/photo_channel",
    "2026", "© all rights reserved", "https://site.example", "PHOTO BANK",
]
FONTS = [
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/calibri.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/Library/Fonts/Arial.ttf",
]


def font(size: int) -> ImageFont.FreeTypeFont:
    for f in FONTS:
        if Path(f).exists():
            try:
                return ImageFont.truetype(f, size)
            except Exception:  # noqa: BLE001
                continue
    return ImageFont.load_default()


def jpeg50(im: Image.Image, tag: str):
    return im.copy(), None, dict(quality=50, subsampling=2)


def resize05(im: Image.Image, tag: str):
    W, H = im.size
    small = im.resize((max(1, W // 2), max(1, H // 2)), Image.LANCZOS)
    return small.resize((W, H), Image.LANCZOS), None, dict(quality=92, subsampling=0)


def screenshot(im: Image.Image, tag: str):
    """Имитация скриншота: перерисовка с масштабом 0.95, светлая рамка, сжатие q=80.

    Геометрия кадра сохраняется (маска остаётся валидной); пиксели рамки
    записываются в маску перекрытия и исключаются из оценки локализации.
    """
    W, H = im.size
    s = 0.95
    tmp = im.resize((max(8, int(W * s)), max(8, int(H * s))), Image.LANCZOS)
    out = im.resize((W, H), Image.LANCZOS)          # мягкая перерисовка всего кадра
    out.paste(tmp, ((W - tmp.size[0]) // 2, (H - tmp.size[1]) // 2))
    d = ImageDraw.Draw(out)
    b = max(4, int(min(W, H) * 0.012))
    d.rectangle([0, 0, W - 1, H - 1], outline=(232, 232, 232), width=b)
    occ = np.zeros((H, W), bool)
    occ[:b, :] = occ[-b:, :] = True
    occ[:, :b] = occ[:, -b:] = True
    return out, occ, dict(quality=80, subsampling=2)



def text_overlay(im: Image.Image, tag: str):
    W, H = im.size
    r = np_rng(f"ovl:{tag}")

    base = im.convert("RGBA")

    # Отдельный прозрачный слой для водяного знака
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)

    # Диагональный водяной знак
    txt = str(r.choice(TEXTS))
    f = font(max(18, int(min(W, H) * 0.075)))

    tw = int(d.textlength(txt, font=f))

    tmp = Image.new(
        "RGBA",
        (tw + 40, int(min(W, H) * 0.14) + 20),
        (0, 0, 0, 0)
    )

    ImageDraw.Draw(tmp).text(
        (20, 8),
        txt,
        font=f,
        fill=(255, 255, 255, int(r.integers(60, 110)))
    )

    tmp = tmp.rotate(
        30,
        expand=True,
        resample=Image.BICUBIC
    )

    layer.alpha_composite(
        tmp,
        (
            (W - tmp.size[0]) // 2,
            (H - tmp.size[1]) // 2
        )
    )

    # Отдельный слой для подписи в углу
    corner = Image.new(
        "RGBA", (W, H), (0, 0, 0, 0)
    )

    txt2 = str(r.choice(TEXTS))
    f2 = font(max(12, int(min(W, H) * 0.035)))

    pad = 6

    x0 = int(r.integers(4, max(5, W // 3)))
    y0 = H - int(min(W, H) * 0.06) - 4

    d = ImageDraw.Draw(corner)

    d.rectangle(
        [
            x0 - pad,
            y0 - pad,
            x0 + int(d.textlength(txt2, font=f2)) + pad,
            y0 + int(min(W, H) * 0.05) + pad
        ],
        fill=(0, 0, 0, int(r.integers(70, 120)))
    )

    d.text(
        (x0, y0),
        txt2,
        font=f2,
        fill=(255, 255, 255, int(r.integers(170, 230)))
    )

    layer = Image.alpha_composite(layer, corner)

    # Маска определяется по прозрачному слою,
    # а не по исходному изображению
    occ = np.asarray(layer)[:, :, 3] > 0

    result = Image.alpha_composite(base, layer)

    return (
        result.convert("RGB"),
        occ,
        dict(quality=85, subsampling=2)
    )





MODES = {
    "jpeg50": jpeg50,
    "resize05": resize05,
    "screenshot": screenshot,
    "text_overlay": text_overlay,
}


def main() -> None:
    (DS / "occlusion" / "text_overlay").mkdir(parents=True, exist_ok=True)
    files: list[tuple[str, Path]] = []
    for sub, d in (("real", IMG_REAL), ("edited", IMG_EDIT)):
        for p in sorted(d.glob("*.jpg")):
            files.append((sub, p))
    print(f"базовых изображений: {len(files)}")

    t0 = time.time()
    n = 0
    for mode, fn in MODES.items():
        out_dir = DIST / mode
        (out_dir / "real").mkdir(parents=True, exist_ok=True)
        (out_dir / "edited").mkdir(parents=True, exist_ok=True)
        (DS / "occlusion" / mode).mkdir(parents=True, exist_ok=True)
        for sub, p in files:
            dst = out_dir / sub / p.name
            occ_path = DS / "occlusion" / mode / f"{p.stem}.png"
            fresh = dst.exists() and dst.stat().st_mtime >= p.stat().st_mtime
            # маски перекрытия обязаны существовать для режимов с наложением,
            # даже если сам вариант искажения уже готов
            need_occ = mode in ("text_overlay", "screenshot") and not occ_path.exists()
            if fresh and not need_occ:
                n += 1
                continue
            im = Image.open(p).convert("RGB")
            out, occ, kw = fn(im, p.stem)
            out.save(dst, **kw)
            if occ is not None:
                save_mask(occ, DS / "occlusion" / mode / f"{p.stem}.png")
            n += 1
        print(f"  {mode}: готово ({time.time() - t0:.0f} с)")
    print(f"всего файлов искажений: {n}")


if __name__ == "__main__":
    main()
