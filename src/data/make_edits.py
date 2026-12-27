"""Этап 2: локальная генерация правок (удаление объекта и вставка объекта).

Запуск (по одной модели за раз — 8 ГБ ОЗУ не позволяют держать две в памяти):

  .venv/bin/python src/data/make_edits.py --generator lama
  .venv/bin/python src/data/make_edits.py --generator sd15
  .venv/bin/python src/data/make_edits.py --generator sd2

Правка формируется строго по формуле (2) статьи:  x' = M ⊙ G(x, M, t) + (1 - M) ⊙ x,
поэтому область вне маски побитово совпадает с подлинным кадром.
Результат: data/dataset/images/edited/*.jpg, masks/edited/*.png,
           data/dataset/edits/*.json (протокол: генератор, зерно, подсказка, маска).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import cv2
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    AREA_STRATA, DS, IMG_EDIT, IMG_REAL, MSK_EDIT, REPO, WEIGHTS, ensure_dirs,
    load_mask, np_rng, read_json, save_mask, write_json,
)

NEGATIVE = "blurry, low quality, jpeg artifacts, watermark, text, extra limbs"
STEPS = 25
GUIDANCE = 7.5
INSERT_STRATUM_P = [0.40, 0.40, 0.20]   # доли вставок с площадью 1-5 / 5-15 / 15-40 %


# --------------------------------------------------------------------------- маски
def mask_rect(W: int, H: int, target: float, r: np.random.Generator) -> np.ndarray:
    """Прямоугольная область заданной площади (стратегия 2 статьи)."""
    for _ in range(200):
        ar = float(np.exp(r.uniform(np.log(0.4), np.log(2.5))))   # соотношение сторон
        h = int(round(np.sqrt(target * W * H / ar)))
        w = int(round(h * ar))
        if not (8 <= w <= W - 8 and 8 <= h <= H - 8):
            continue
        x = int(r.integers(4, W - w - 4))
        y = int(r.integers(4, H - h - 4))
        m = np.zeros((H, W), bool)
        m[y:y + h, x:x + w] = True
        return m
    m = np.zeros((H, W), bool)
    m[H // 4:3 * H // 4, W // 4:3 * W // 4] = True
    return m


def mask_stroke(W: int, H: int, target: float, r: np.random.Generator) -> np.ndarray:
    """Свободный штрих кистью заданной площади (стратегия 3 статьи)."""
    for _ in range(200):
        n_ctrl = int(r.integers(3, 6))
        cx = r.uniform(0.1, 0.9, n_ctrl) * W
        cy = r.uniform(0.1, 0.9, n_ctrl) * H
        t = np.linspace(0, 1, 220)
        # кубическая интерполяция по контрольным точкам (Catmull-Rom)
        pts = np.stack([cx, cy], 1)
        ext = np.vstack([pts[0], pts, pts[-1]])
        curve = []
        segs = len(ext) - 3
        for i in range(segs):
            p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
            tt = t[(t >= i / segs) & (t <= (i + 1) / segs)]
            if len(tt) == 0:
                continue
            u = (tt - i / segs) * segs
            u = u[:, None]
            p = 0.5 * ((2 * p1) + (-p0 + p2) * u +
                       (2 * p0 - 5 * p1 + 4 * p2 - p3) * u ** 2 +
                       (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3)
            curve.append(p)
        curve = np.vstack(curve)
        # длина ломаной
        d = np.sqrt(((np.diff(curve, axis=0)) ** 2).sum(1)).sum()
        width = int(round(target * W * H / max(d, 1.0)))
        width = int(np.clip(width, 10, 110))
        img = Image.new("L", (W, H), 0)
        ImageDraw.Draw(img).line([tuple(p) for p in curve], fill=255, width=width, joint="curve")
        m = np.array(img) > 127
        f = m.mean()
        if target * 0.6 <= f <= target * 1.6 and 0.008 <= f <= 0.42:
            return m
    return mask_rect(W, H, target, r)


def build_mask(entry: dict) -> np.ndarray:
    """Маска правки по стратегии из плана."""
    W, H = entry["width"], entry["height"]
    strat = entry["mask_strategy"]
    if strat == "object":
        m = Image.new("L", (W, H), 0)
        ImageDraw.Draw(m).polygon([tuple(p) for p in entry["object_polygon"]], fill=255)
        arr = np.array(m) > 127
        # дилатация на ~4 px: снимает остаточный контур удаляемого объекта,
        # маска описывает фактически перегенерированную область
        k = max(3, int(min(W, H) * 0.012) | 1)
        return cv2.dilate(arr.astype(np.uint8), np.ones((k, k), np.uint8), iterations=1) > 0
    r = np_rng(f"mask:{entry['base_id']}:{strat}")
    if strat == "rect":
        si = r.choice(len(AREA_STRATA), p=INSERT_STRATUM_P)
        lo, hi = AREA_STRATA[si]
        target = float(r.uniform(lo, hi))
        return mask_rect(W, H, target, r)
    if strat == "stroke":
        si = r.choice(len(AREA_STRATA), p=INSERT_STRATUM_P)
        lo, hi = AREA_STRATA[si]
        target = float(r.uniform(lo, hi))
        return mask_stroke(W, H, target, r)
    raise ValueError(strat)


# ----------------------------------------------------------------------- генераторы
class Lama:
    """Feed-forward inpainting без текстовой подсказки (big-lama, ONNX, вход 512x512)."""

    name = "lama"
    SIZE = 512

    def __init__(self) -> None:
        import onnxruntime as ort
        p = WEIGHTS / "lama" / "lama_fp32.onnx"
        assert p.exists(), f"нет весов: {p} (см. download_models.py)"
        self.sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])

    def __call__(self, img: np.ndarray, mask: np.ndarray, prompt: str) -> np.ndarray:
        H, W = mask.shape
        assert H <= self.SIZE and W <= self.SIZE, f"кадр {H}x{W} больше входа модели"
        im = np.pad(img, ((0, self.SIZE - H), (0, self.SIZE - W), (0, 0)), mode="symmetric")
        mk = np.pad(mask, ((0, self.SIZE - H), (0, self.SIZE - W)), mode="constant")
        x = im.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        m = mk.astype(np.float32)[None, None]
        out = self.sess.run(None, {"image": x, "mask": m})[0][0].transpose(1, 2, 0)
        # экспорт отдаёт значения в диапазоне 0..255 (проверено на калибровочном кадре)
        return np.clip(out, 0, 255)[:H, :W].round().astype(np.uint8)


def qc_metrics(img: np.ndarray, out: np.ndarray, mask: np.ndarray) -> dict:
    """Контроль качества по скомпонованному результату.

    changed  — среднее абсолютное изменение внутри маски (правка вообще видна?)
    lap_ratio— отношение дисперсии лапласиана в области к вне области
               (слишком малое = плоская заливка, слишком большое = мусор)
    seam     — цветовое расхождение заливки с кольцом вокруг маски (стык)
    """
    g = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    outside = ~mask
    eps = 1e-6
    lap_ratio = float(lap[mask].var() / (lap[outside].var() + eps)) if outside.any() else 1.0
    ring = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    ring &= ~mask
    if ring.sum() > 16:
        seam = float(np.linalg.norm(out[mask].mean(0) - out[ring].mean(0)) / 255.0)
    else:
        seam = 0.0
    changed = float(np.abs(out.astype(np.int16) - img.astype(np.int16))[mask].mean())
    return {"lap_ratio": round(lap_ratio, 4), "seam": round(seam, 4),
            "mean_abs_change_in_mask": round(changed, 2)}


def qc_ok(role: str, m: dict, area: float = 0.0) -> bool:
    """Пороги подобраны по ручному просмотру спорных случаев.

    Решающий признак брака удаления — цветовой стык заливки с фоном, а не
    гладкость области: на гладком фоне (скатерть, стена, небо) корректное
    удаление тоже даёт низкую дисперсию лапласиана. Проверка стыка применяется
    к областям от 5 % кадра: на маленьких масках кольцо вокруг области
    захватывает край объекта и даёт ложный брак.
    """
    if m["mean_abs_change_in_mask"] < 10.0:
        return False                       # правка не изменила кадр
    if role == "removal":
        return not (area >= 0.05 and m["seam"] > 0.30)
    return 0.05 <= m["lap_ratio"] <= 20.0   # заливка одним цветом или мусор


class DiffusionInpaint:
    """Stable Diffusion 1.5 / 2 inpainting через diffusers (MPS, fp16)."""

    def __init__(self, tag: str) -> None:
        import torch
        from diffusers import AutoPipelineForInpainting
        self.name = tag
        self.torch = torch
        path = WEIGHTS / tag
        assert path.exists(), f"нет весов: {path}"
        pipe = AutoPipelineForInpainting.from_pretrained(
            str(path), dtype=torch.float16, variant="fp16",
            safety_checker=None, requires_safety_checker=False,
        )
        pipe.set_progress_bar_config(disable=True)
        pipe.vae.enable_slicing()
        self.pipe = pipe.to("mps")

    def __call__(self, img: np.ndarray, mask: np.ndarray, prompt: str, seed: int) -> np.ndarray:
        t = self.torch
        H, W = mask.shape
        image = Image.fromarray(img)
        m = Image.fromarray((mask * 255).astype(np.uint8), mode="L")
        g = t.Generator(device="cpu").manual_seed(seed)
        out = self.pipe(
            prompt=prompt, negative_prompt=NEGATIVE, image=image, mask_image=m,
            width=W, height=H, num_inference_steps=STEPS, guidance_scale=GUIDANCE,
            generator=g,
        ).images[0]
        return np.asarray(out.convert("RGB"))


# ---------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator", required=True, choices=["lama", "sd15", "sd2"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--time-budget", type=float, default=0.0, help="секунд; 0 = без лимита")
    args = ap.parse_args()

    ensure_dirs()
    (DS / "edits").mkdir(parents=True, exist_ok=True)
    plan = read_json(DS / "plan.json")
    todo = [p for p in plan if p["generator"] == args.generator]
    todo = [p for p in todo if args.force or not (IMG_EDIT / f"e_{p['base_id']:012d}.jpg").exists()]
    if args.limit:
        todo = todo[: args.limit]
    print(f"[{args.generator}] к обработке: {len(todo)}")

    model = Lama() if args.generator == "lama" else DiffusionInpaint(args.generator)
    t0 = time.time()
    done = 0
    rejected: list[dict] = []
    for entry in todo:
        if args.time_budget and time.time() - t0 > args.time_budget:
            print("бюджет времени исчерпан, останавливаюсь")
            break
        bid = entry["base_id"]
        name = f"e_{bid:012d}"
        img = np.asarray(Image.open(IMG_REAL / f"r_{bid:012d}.jpg").convert("RGB"))
        mask = build_mask(entry)
        if mask.mean() < 0.004:
            print(f"  {name}: маска слишком мала ({mask.mean():.4f}), пропуск")
            continue
        seed = int.from_bytes(__import__("hashlib").sha256(
            f"42:{bid}:{entry['generator']}".encode()).digest()[:4], "big")
        prompt = entry["prompt"]
        if prompt and entry["generator"] != "lama":
            prompt = f"{prompt}, photograph"
        ts = time.time()
        best = None
        qc = "ok"
        for attempt in range(4):
            m_use = mask
            if args.generator == "lama" and attempt > 0:
                # LaMa детерминирована: варьируем только размер маски
                k = 3 + 4 * attempt
                m_use = cv2.dilate(mask.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
            try:
                if args.generator == "lama":
                    gen = model(img, m_use, prompt)
                else:
                    gen = model(img, m_use, prompt, seed + attempt * 7919)
            except Exception as e:  # noqa: BLE001
                print(f"  {name}: ОШИБКА {type(e).__name__}: {e}")
                break
            cand = img.copy()
            cand[m_use] = gen[m_use]
            met = qc_metrics(img, cand, m_use)
            if best is None or met["mean_abs_change_in_mask"] > best[1]["mean_abs_change_in_mask"]:
                best = (gen, met, m_use)
            if qc_ok(entry["role"], met, float(m_use.mean())):
                best, qc = (gen, met, m_use), "ok"
                break
            qc = f"retry_{attempt + 1}"
        if best is None:
            continue
        gen, met, mask = best
        if not qc_ok(entry["role"], met, float(mask.mean())):
            rejected.append({"base_id": bid, "generator": args.generator,
                             "role": entry["role"], "reason": qc, **met})
            print(f"  {name}: брак ({qc}), отбраковано")
            continue
        changed = met["mean_abs_change_in_mask"]
        # композит строго по маске: x' = M ⊙ G + (1 - M) ⊙ x
        out = img.copy()
        out[mask] = gen[mask]
        Image.fromarray(out).save(IMG_EDIT / f"{name}.jpg", quality=92, subsampling=0, optimize=True)
        save_mask(mask, MSK_EDIT / f"{name}.png")
        write_json(DS / "edits" / f"{name}.json", {
            "base_id": bid,
            "file": f"{name}.jpg",
            "role": entry["role"],
            "generator": entry["generator"],
            "prompt": prompt,
            "prompt_type": entry["prompt_type"],
            "seed": seed,
            "mask_strategy": entry["mask_strategy"],
            "mask_area": round(float(mask.mean()), 5),
            "obj_category": entry["coco_category"],
            "obj_supercategory": entry["coco_supercategory"],
            "mean_abs_change_in_mask": round(changed, 2),
            "lap_ratio": met["lap_ratio"],
            "seam": met["seam"],
            "qc": qc,
            "seconds": round(time.time() - ts, 2),
        })
        done += 1
        if done % 10 == 0 or done == len(todo):
            el = time.time() - t0
            print(f"  {done}/{len(todo)}  {el / max(done, 1):.1f} с/шт, "
                  f"осталось ~{(len(todo) - done) * el / max(done, 1) / 60:.0f} мин")
    print(f"[{args.generator}] готово: {done}, отбраковано: {len(rejected)}")
    if rejected:
        rp = DS / "rejected.json"
        prev = read_json(rp) if rp.exists() else []
        prev = [r for r in prev if r["base_id"] not in {x["base_id"] for x in rejected}]
        write_json(rp, prev + rejected)
        print(f"брак записан: {rp}")


if __name__ == "__main__":
    main()
