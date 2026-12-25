"""Перепроверка уже сгенерированных правок новым контролем качества.

Находит правки, не прошедшие пороги qc_ok (см. make_edits.py), удаляет их файлы
(изображение, маску, протокол) и печатает список base_id, которые нужно
перегенерировать. Сами правки не создаёт — их пересобирает make_edits.py,
который пропускает готовые файлы и потому обработает только удалённые.

Запуск: .venv/bin/python src/data/rescue_edits.py [--apply]
Без --apply только показывает список.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DS, IMG_EDIT, IMG_REAL, MSK_EDIT, read_json, write_json  # noqa: E402
from make_edits import qc_metrics, qc_ok  # noqa: E402


def main() -> None:
    apply = "--apply" in sys.argv
    bad, good = [], 0
    for p in sorted((DS / "edits").glob("e_*.json")):
        e = read_json(p)
        bid = e["base_id"]
        ep = IMG_EDIT / e["file"]
        mp = MSK_EDIT / f"{p.stem}.png"
        rp = IMG_REAL / f"r_{bid:012d}.jpg"
        if not (ep.exists() and mp.exists() and rp.exists()):
            bad.append({**e, "reason": "нет файлов"})
            continue
        img = np.asarray(cv2.cvtColor(cv2.imread(str(rp)), cv2.COLOR_BGR2RGB))
        out = np.asarray(cv2.cvtColor(cv2.imread(str(ep)), cv2.COLOR_BGR2RGB))
        mask = np.array(cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)) > 127
        if img.shape != out.shape:
            bad.append({**e, "reason": "размеры не совпадают"})
            continue
        met = qc_metrics(img, out, mask)
        if qc_ok(e["role"], met, float(mask.mean())):
            good += 1
            continue
        bad.append({**e, **met, "reason": "qc"})

    print(f"прошло контроль: {good}, к переделке: {len(bad)}")
    print("по генераторам:", dict(Counter(b["generator"] for b in bad)))
    print("по ролям:", dict(Counter(b["role"] for b in bad)))
    for b in bad[:40]:
        print(f"   e_{b['base_id']:012d} {b['generator']:5s} {b['role']:8s} "
              f"lap={b.get('lap_ratio')} seam={b.get('seam')} ch={b.get('mean_abs_change_in_mask')}")
    if apply:
        for b in bad:
            bid = b["base_id"]
            for f in (IMG_EDIT / f"e_{bid:012d}.jpg", MSK_EDIT / f"e_{bid:012d}.png",
                      DS / "edits" / f"e_{bid:012d}.json"):
                if f.exists():
                    f.unlink()
        write_json(DS / "to_regen.json", bad)
        print(f"удалено файлов брака: {len(bad)}; список: {DS / 'to_regen.json'}")


if __name__ == "__main__":
    main()
