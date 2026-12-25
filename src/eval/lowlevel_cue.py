"""Разведочный контроль: детектирует ли правку один низкоуровневый признак.

Парный дизайн: для каждого кадра с правкой берётся та же область на подлинной
версии того же кадра (контроль) — сравниваются распределения признака.
Считается AUC разделения «правка / подлинник» для признаков:
  vis  = |log2(дисперсия лапласиана в области / вне области)|
  hf   = |log2(отношение энергии высокочастотного остатка)|
Оба режима: без искажений и после JPEG q=50. AUC ≈ 0.5 означает, что признак
не работает и задача требует семантических сигналов (что и проверяет статья).

Запуск: .venv/bin/python src/eval/lowlevel_cue.py
Результат: results/lowlevel_cue.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from common import DS, IMG_EDIT, IMG_REAL, MSK_EDIT, REPO, load_mask  # noqa: E402


def feats(img: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    out = ~mask
    lap = cv2.Laplacian(g, cv2.CV_32F)
    hf = g - cv2.medianBlur(g.astype(np.uint8), 3).astype(np.float32)
    eps = 1e-6
    lr = lap[mask].var() / (lap[out].var() + eps)
    hr = hf[mask].var() / (hf[out].var() + eps)
    return (abs(float(np.log2(max(lr, eps)))), abs(float(np.log2(max(hr, eps)))))


def auc(pos: list[float], neg: list[float]) -> float:
    """AUC через статистику Манна—Уитни (без внешних зависимостей)."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    allv = np.concatenate([pos, neg])
    ranks = np.empty_like(allv)
    order = np.argsort(allv, kind="mergesort")
    ranks[order] = np.arange(1, len(allv) + 1)
    # средние ранги для совпадающих значений
    u = np.unique(allv)
    for v in u:
        sel = allv == v
        if sel.sum() > 1:
            ranks[sel] = ranks[sel].mean()
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main() -> None:
    keys = sorted(p.stem for p in (DS / "edits").glob("*.json"))
    rows = []
    for k in keys:
        ep, mp = IMG_EDIT / f"{k}.jpg", MSK_EDIT / f"{k}.png"
        bid = int(k.split("_")[1])
        rp = IMG_REAL / f"r_{bid:012d}.jpg"
        if not (ep.exists() and mp.exists() and rp.exists()):
            continue
        mask = load_mask(mp)
        ed = cv2.cvtColor(cv2.imread(str(ep)), cv2.COLOR_BGR2RGB)
        re = cv2.cvtColor(cv2.imread(str(rp)), cv2.COLOR_BGR2RGB)
        if ed.shape != re.shape:
            continue
        row = {"file": f"{k}.jpg"}
        for tag, im in (("", ed), ("_jpeg50", None)):
            if tag == "_jpeg50":
                ok, buf = cv2.imencode(".jpg", cv2.cvtColor(ed, cv2.COLOR_RGB2BGR),
                                       [int(cv2.IMWRITE_JPEG_QUALITY), 50])
                im = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            v_e, h_e = feats(im, mask)
            v_r, h_r = feats(re, mask)
            row[f"vis_edit{tag}"] = v_e
            row[f"vis_real{tag}"] = v_r
            row[f"hf_edit{tag}"] = h_e
            row[f"hf_real{tag}"] = h_r
        rows.append(row)

    if not rows:
        print("нет готовых правок")
        return
    res = {"n_pairs": len(rows)}
    for tag, name in (("", "без искажений"), ("_jpeg50", "JPEG q=50")):
        res[f"auc_vis_{tag or 'none'}"] = round(
            auc([r[f"vis_edit{tag}"] for r in rows], [r[f"vis_real{tag}"] for r in rows]), 4)
        res[f"auc_hf_{tag or 'none'}"] = round(
            auc([r[f"hf_edit{tag}"] for r in rows], [r[f"hf_real{tag}"] for r in rows]), 4)
        res[f"median_vis_edit_{tag or 'none'}"] = round(
            float(np.median([r[f"vis_edit{tag}"] for r in rows])), 3)
        res[f"median_vis_real_{tag or 'none'}"] = round(
            float(np.median([r[f"vis_real{tag}"] for r in rows])), 3)
    out = REPO / "results" / "lowlevel_cue.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("сохранено:", out)


if __name__ == "__main__":
    main()
