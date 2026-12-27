"""Второй этап спасения: удаления, которые LaMa не смогла выполнить корректно.

LaMa детерминирована: если заливка не совпадает с фоном, повторный прогон с
большей маской может не помочь. Такие кадры переводятся в правки типа «вставка»
(генератор Stable Diffusion 1.5 / 2, прямоугольная маска, посторонний объект) — это
сохраняет свойство «у каждой исходной фотографии есть правленая версия» и не
оставляет в наборе плоских блобов. Изменения вносятся в plan.json, после чего
достаточно перезапустить make_edits.py для sd15 и sd2.

Запуск: .venv/bin/python src/data/rescue_rejected.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import COCO_INST, DS, read_json, rng, write_json  # noqa: E402


def main() -> None:
    rp = DS / "rejected.json"
    if not rp.exists():
        print("нет отбракованных правок")
        return
    rejected = read_json(rp)
    plan = read_json(DS / "plan.json")
    by_id = {p["base_id"]: p for p in plan}

    coco = read_json(COCO_INST)
    present = {p["coco_category"] for p in plan}
    foreign = sorted({c["name"] for c in coco["categories"] if c["name"] not in present})
    r = rng("rescue_prompts")

    moved, fixed, still = [], [], []
    for i, rej in enumerate(rejected):
        p = by_id.get(rej["base_id"])
        if p is None:
            continue
        if rej["role"] == "removal":
            # LaMa не справилась: переводим кадр во вставку диффузионной моделью
            p["role"] = "insert"
            p["generator"] = "sd15" if i % 2 == 0 else "sd2"
            p["mask_strategy"] = "rect"
            moved.append(rej["base_id"])
        else:
            fixed.append(rej["base_id"])
        # в обоих случаях гарантируем содержательную подсказку: посторонний объект
        p["prompt_type"] = "foreign_object"
        p["prompt"] = "a " + r.choice(foreign)

    write_json(DS / "plan.json", plan)
    write_json(rp, still)
    print(f"переведено во вставки: {len(moved)}")
    print(f"сменена подсказка на посторонний объект: {len(fixed)}")
    print("перезапустить: make_edits.py --generator sd15 и --generator sd2")


if __name__ == "__main__":
    main()
