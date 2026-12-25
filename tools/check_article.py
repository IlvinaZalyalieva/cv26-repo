"""Проверка статьи по чек-листу рецензента (PROMPT.md).

Скрипт разбирает исходники статьи и печатает нарушения по пунктам 3.1–3.20,
которые можно проверить формально: порядок введения ссылок, оформление
библиографии по ГОСТ, наличие ссылок на сборник кафедры, запрещённые слова,
падежи, упоминания рисунков и таблиц, URL в тексте.

Запуск: .venv/bin/python tools/check_article.py [каталог статьи]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else \
    Path(__file__).resolve().parents[1]

FORBIDDEN_FIRST_PERSON = [
    "мы", "нам", "нас", "нами", "наш", "наша", "наше", "наши", "нашим",
    "нашими", "наших", "нашем", "нашей",
]
UNRELIABLE = ["препринт", "по их заявлению", "не проверял", "не проверялась",
              "ориентировочн", "не вполне достоверн", "оценка, а не измерение",
              "выбраны произвольно"]


def strip_comments(tex: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", tex)


def main() -> None:
    files = [SRC / "article.tex"] + sorted((SRC / "sections").glob("*.tex"))
    body = "\n".join(strip_comments(p.read_text(encoding="utf-8"))
                     for p in files if p.exists())
    bib = strip_comments((SRC / "bibliography.tex").read_text(encoding="utf-8"))
    problems: list[str] = []

    # --- 3.3 аннотация и ключевые слова ---
    art = strip_comments((SRC / "article.tex").read_text(encoding="utf-8"))
    m = re.search(r"\\abstract\{(.*?)\}\s*$", art, re.S | re.M)
    abstract = m.group(1) if m else ""
    if "В работе" not in abstract:
        problems.append("3.3 аннотация: нет оборота «В работе …»")
    kw = re.search(r"\\keywords\{(.*?)\}", art, re.S)
    n_kw = len([x for x in kw.group(1).split(",") if x.strip()]) if kw else 0
    if not 3 <= n_kw <= 5:
        problems.append(f"3.3 ключевых слов {n_kw}, нужно 3–5")

    # --- 3.4 обязательные разделы ---
    need = ["Введение", "Анализ работ", "Постановка задачи", "Решение", "Заключение"]
    titles = re.findall(r"\\section\{([^}]*)\}", body)
    for n in need:
        if n not in titles:
            alt = "Обзор работ" if n == "Анализ работ" else None
            if not (alt and alt in titles):
                problems.append(f"3.4 нет раздела «{n}»")

    # --- 3.5/3.6/3.8 рисунки и таблицы ---
    figs = re.findall(r"\\begin\{figure\*?\}(.*?)\\end\{figure\*?\}", body, re.S)
    tabs = re.findall(r"\\begin\{table\*?\}(.*?)\\end\{table\*?\}", body, re.S)
    for i, f in enumerate(figs, 1):
        if "\\includegraphics" not in f:
            problems.append(f"3.5 рисунок {i}: нет \\includegraphics")
        if "\\caption" not in f:
            problems.append(f"3.5 рисунок {i}: нет подписи")
        cap = re.search(r"\\caption\{(.*?)\}", f, re.S)
        if cap and "\\includegraphics" in f and f.index("\\caption") < f.index("\\includegraphics"):
            problems.append(f"3.5 рисунок {i}: подпись должна быть ПОД рисунком")
    for i, t in enumerate(tabs, 1):
        if "\\begin{tabular" not in t:
            problems.append(f"3.5 таблица {i}: нет среды tabular")
        if "\\caption" not in t:
            problems.append(f"3.5 таблица {i}: нет подписи")
        if "\\includegraphics" in t:
            problems.append(f"3.5 таблица {i}: таблица вставлена картинкой")
        cap = re.search(r"\\caption\{(.*?)\}", t, re.S)
        if cap and "\\begin{tabular" in t and t.index("\\caption") > t.index("\\begin{tabular"):
            problems.append(f"3.5 таблица {i}: подпись должна быть НАД таблицей")
    if not figs:
        problems.append("3.6 в статье нет рисунков")
    if not tabs:
        problems.append("3.6 в статье нет таблиц")

    # упоминание до появления
    for label in re.findall(r"\\label\{(fig:[^}]*|tab:[^}]*)\}", body):
        pos_def = body.index(f"\\label{{{label}}}")
        ref = re.search(r"\\ref\{" + re.escape(label) + r"\}", body)
        if not ref:
            problems.append(f"3.8 {label}: нет ссылки в тексте")
        elif ref.start() > pos_def:
            problems.append(f"3.8 {label}: ссылка идёт ПОСЛЕ появления объекта")

    # --- 3.9/3.10/3.11/3.111 библиография ---
    items = re.findall(r"\\bibitem\{([^}]*)\}", bib)
    if "\\begin{thebibliography}" not in bib:
        problems.append("3.9 список литературы не через thebibliography")
    gost = sum(1 for b in re.findall(r"\\bibitem\{[^}]*\}(.*?)(?=\\bibitem|\Z)", bib, re.S)
               if "//" in b)
    if gost < len(items) * 0.5:
        problems.append(f"3.9 по ГОСТ оформлено {gost} из {len(items)} записей "
                        f"(признак — «//» перед названием издания)")
    coll = re.findall(r"Сборник статей|семинара кафедры|EDN", bib)
    if len(re.findall(r"EDN", bib)) < 2:
        problems.append(f"3.9 статей сборника кафедры с EDN: "
                        f"{len(re.findall(r'EDN', bib))}, нужно 2–3")
    if not re.search(r"URL:.*дата обращения", bib, re.S):
        problems.append("3.111 нет ни одной ссылки на электронный ресурс "
                        "с URL и датой обращения")

    # порядок введения ссылок
    order: list[str] = []
    for m in re.finditer(r"\\cite\{([^}]*)\}", body):
        for k in m.group(1).split(","):
            k = k.strip()
            if k and k not in order:
                order.append(k)
    if order != items[:len(order)]:
        first_bad = next((i for i, (a, b) in enumerate(zip(order, items), 1) if a != b), None)
        problems.append(f"3.12 порядок ссылок нарушен на позиции {first_bad}: "
                        f"в тексте {order[:max(0, (first_bad or 1) + 2)]}, "
                        f"в списке {items[:max(0, (first_bad or 1) + 2)]}")
    unused = [i for i in items if i not in order]
    if unused:
        problems.append(f"3.10 в списке {len(unused)} записей без ссылки из текста: {unused[:5]}")
    missing = [o for o in order if o not in items]
    if missing:
        problems.append(f"3.10 ссылки без записи в списке: {missing[:5]}")

    # --- 3.11 ссылка на датасет ---
    urls = re.findall(r"https?://[^\s\}]+", body)
    if not urls:
        problems.append("3.11 нет прямой ссылки на датасет (URL)")

    # --- 3.13/3.14 запрещённые слова ---
    for w in UNRELIABLE:
        for m in re.finditer(w, body, re.I):
            problems.append(f"3.13 «{m.group(0)}»: {body[max(0, m.start()-60):m.end()+60].strip()[:120]}")
    for w in FORBIDDEN_FIRST_PERSON:
        for m in re.finditer(rf"\b{w}\b", body, re.I):
            problems.append(f"3.14 первое лицо: «{m.group(0)}» — "
                            f"{body[max(0, m.start()-50):m.end()+50].strip()[:110]}")

    # --- 3.15 падеж после «задача»/«проблема» ---
    for m in re.finditer(r"(задач[аиуеы]|проблем[аыуе])\s+([а-яё]+(?:ть|ться))\b", body, re.I):
        problems.append(f"3.15 «{m.group(0)}» → нужно существительное "
                        f"(«задача {m.group(2)[:-2]}ния» и т. п.)")

    # --- 3.16 русское сокращение рядом с нерусским именем ---
    for m in re.finditer(r"([А-ЯЁ]{2,6})\s+и\s+([A-Z][A-Za-z0-9.\-]+)", body):
        problems.append(f"3.16 «{m.group(0)}» — русское сокращение рядом с нерусским именем")

    # --- 3.20 URL репозитория в тексте ---
    for m in re.finditer(r"(github\.com|gitlab\.com)[^\s\}]*", body):
        problems.append(f"3.20 ссылка на репозиторий в тексте: {m.group(0)}")

    # --- 3.5 нумерация таблиц ---
    if "\\thetable" not in art:
        problems.append("3.5 нумерация таблиц не переопределена на арабскую "
                        "(\\renewcommand{\\thetable}{\\arabic{table}})")

    print(f"источник: {SRC}")
    print(f"разделы: {titles}")
    print(f"рисунков: {len(figs)}, таблиц: {len(tabs)}, записей в списке: {len(items)}, "
          f"новых ссылок в тексте: {len(order)}")
    print()
    if not problems:
        print("нарушений по формальным пунктам не найдено")
        return
    print(f"НАРУШЕНИЙ: {len(problems)}")
    seen = set()
    for p in problems:
        if p in seen:
            continue
        seen.add(p)
        print(" -", p)


if __name__ == "__main__":
    main()
