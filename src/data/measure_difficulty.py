"""Этап 5б: измерение низкоуровневой заметности правки.

Отвечает на вопрос «насколько правку видно по низкоуровневым признакам»:
для каждой правки считается отношение высокочастотной энергии внутри области
правки к той же величине вне неё. Значение около 1 означает, что область
неотличима по шуму и детализации от остального кадра (трудный случай),
сильное отклонение — что правка видна «на глаз» (лёгкий случай).

Метрики (все считаются на изображении с правкой, пиксели перекрытия исключаются):
  lap_ratio   — отношение дисперсии лапласиана в области к вне области
  hf_ratio    — отношение энергии высокочастотного остатка (медианный фильтр 3x3)
  edge_ratio  — отношение плотности границ Кэнни
  visibility  — |log2(lap_ratio)|, основная ось стратификации по трудности

Запуск: .venv/bin/python src/data/measure_difficulty.py
Результат: data/dataset/difficulty.csv, поле difficulty_stratum в metadata.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DS, IMG_EDIT, MSK_EDIT, atomic_csv, load_mask, read_json  # noqa: E402


def metrics(img: np.ndarray, mask: np.ndarray, occ: np.ndarray | None) -> dict:
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    valid = ~mask if occ is None else (~mask & ~occ)
    inside = mask if occ is None else (mask & ~occ)
    if inside.sum() < 64 or valid.sum() < 64:
        return {}
    lap = cv2.Laplacian(g, cv2.CV_32F)
    hf = g - cv2.medianBlur(g.astype(np.uint8), 3).astype(np.float32)
    edges = cv2.Canny(g.astype(np.uint8), 60, 160) > 0
    ring = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    ring &= ~mask
    if ring.sum() > 16:
        seam = float(np.linalg.norm(img[mask].mean(0) - img[ring].mean(0)) / 255.0)
    else:
        seam = 0.0
    eps = 1e-6
    lap_r = float(lap[inside].var() / (lap[valid].var() + eps))
    hf_r = float(hf[inside].var() / (hf[valid].var() + eps))
    edge_r = float(edges[inside].mean() / (edges[valid].mean() + eps))
    return {
        "seam": round(seam, 4),
        "lap_ratio": round(lap_r, 4),
        "hf_ratio": round(hf_r, 4),
        "edge_ratio": round(edge_r, 4),
        "visibility": round(abs(float(np.log2(max(lap_r, eps)))), 3),
    }


def main() -> None:
    edits = {p.stem: read_json(p) for p in sorted((DS / "edits").glob("*.json"))}
    rows = []
    for key, e in sorted(edits.items()):
        ep = IMG_EDIT / e["file"]
        mp = MSK_EDIT / f"{key}.png"
        if not ep.exists() or not mp.exists():
            continue
        img = np.asarray(cv2.cvtColor(cv2.imread(str(ep)), cv2.COLOR_BGR2RGB))
        mask = load_mask(mp)
        m = metrics(img, mask, None)
        if not m:
            continue
        # то же измерение после JPEG q=50: показывает, что остаётся от
        # низкоуровневого сигнала в реальном канале распространения
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                               [int(cv2.IMWRITE_JPEG_QUALITY), 50])
        j = metrics(cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB),
                    mask, None) if ok else {}
        m["lap_ratio_jpeg50"] = j.get("lap_ratio", "")
        m["visibility_jpeg50"] = j.get("visibility", "")
        m.update({
            "file": e["file"], "base_id": e["base_id"], "role": e["role"],
            "generator": e["generator"], "mask_strategy": e["mask_strategy"],
            "prompt_type": e["prompt_type"], "mask_area": e["mask_area"],
            "obj_supercategory": e["obj_supercategory"],
            "mean_abs_change": e["mean_abs_change_in_mask"],
        })
        rows.append(m)

    if not rows:
        print("нет готовых правок — сначала запустите make_edits.py")
        return
    vals = sorted(r["visibility"] for r in rows)
    q1, q2 = vals[len(vals) // 3], vals[2 * len(vals) // 3]
    for r in rows:
        r["difficulty_stratum"] = ("трудная" if r["visibility"] <= q1
                                   else "средняя" if r["visibility"] <= q2 else "лёгкая")
    fields = ["file", "base_id", "role", "generator", "mask_strategy", "prompt_type",
              "obj_supercategory", "mask_area", "mean_abs_change", "lap_ratio",
              "hf_ratio", "edge_ratio", "seam", "visibility", "difficulty_stratum",
              "lap_ratio_jpeg50", "visibility_jpeg50"]
    atomic_csv(DS / "difficulty.csv", rows, fields)

    import collections
    print(f"правок измерено: {len(rows)}")
    print("страты трудности:", dict(collections.Counter(r["difficulty_stratum"] for r in rows)))
    for grp in ("role", "generator"):
        print(f"visibility по {grp}:")
        for k in sorted({r[grp] for r in rows}):
            v = [r["visibility"] for r in rows if r[grp] == k]
            lr = [r["lap_ratio"] for r in rows if r[grp] == k]
            print(f"   {k:8s} n={len(v):3d} visibility медиана {np.median(v):.2f}, "
                  f"lap_ratio медиана {np.median(lr):.2f}")
    vis = np.mean([not (0.5 <= r["lap_ratio"] <= 2) for r in rows]) * 100
    vis50 = np.mean([not (0.5 <= r["lap_ratio_jpeg50"] <= 2)
                     for r in rows if r["lap_ratio_jpeg50"] != ""]) * 100
    print(f"доля низкоуровнево видимых правок: {vis:.0f}% без искажений, "
          f"{vis50:.0f}% после JPEG q=50")


if __name__ == "__main__":
    main()
