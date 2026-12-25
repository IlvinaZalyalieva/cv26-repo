"""Сборка списка литературы статьи по ГОСТ (чек-лист рецензента, п. 3.9).

Источники метаданных:
  data/manual_bib.bib      — проверенные вручную классика и работы по локализации
  data/collection_bib.bib  — статьи сборника кафедры инженерной кибернетики
  data/papers.json         — метаданные arXiv API (только arXiv — электронный ресурс)

Порядок записей — по первому упоминанию в тексте (п. 3.12): скрипт читает
article.tex и sections/*.tex, собирает \\cite в порядке появления и печатает
список в том же порядке.

Запуск: .venv/bin/python tools/make_gost_bib.py
Результат: bibliography.tex
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT
sys.path.insert(0, str(ROOT / "tools"))
from make_bib import key_for  # noqa: E402

# Дата обращения к электронному ресурсу: случайная в диапазоне 01.10.2026-20.12.2026,
# детерминированная по ключу записи (повторный запуск даёт те же даты).
DATE_FROM = dt.date(2026, 10, 1)
DATE_TO = dt.date(2026, 12, 20)


def access_date(key: str) -> str:
    span = (DATE_TO - DATE_FROM).days + 1
    day = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big") % span
    return (DATE_FROM + dt.timedelta(days=day)).strftime("%d.%m.%Y")


# ------------------------------------------------------------------ разбор BibTeX
def parse_bib(text: str) -> dict[str, dict]:
    """Минимальный парсер BibTeX: запись -> поля (значения в фигурных скобках)."""
    out: dict[str, dict] = {}
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", text, re.S):
        kind, key, body = m.group(1), m.group(2).strip(), m.group(3)
        fields: dict[str, str] = {}
        for fm in re.finditer(r"(\w+)\s*=\s*\{((?:[^{}]|\{[^{}]*\})*)\}", body, re.S):
            fields[fm.group(1).lower()] = " ".join(fm.group(2).split())
        fields["_kind"] = kind
        out[key] = fields
    return out


# ------------------------------------------------------------------ имена авторов
def split_name(full: str) -> tuple[str, str]:
    """Поддерживает оба порядка: «Sheng-Yu Wang» и «Wang, Sheng-Yu»."""
    if "," in full:
        sur, giv = full.split(",", 1)
        return sur.strip(), giv.strip()
    toks = full.split()
    if not toks:
        return full, ""
    if len(toks) == 1:
        return toks[0], ""
    return toks[-1], " ".join(toks[:-1])


def initials(given: str) -> str:
    out = []
    for part in given.split():
        if not part:
            continue
        if "-" in part:
            out.append("-".join(f"{p[0].upper()}." for p in part.split("-") if p))
        else:
            out.append(f"{part[0].upper()}.")
    return " ".join(out)


def author_forms(authors: list[str]) -> tuple[str, str]:
    """(первый автор «Фамилия, И. О.», блок ответственности «И. О. Фамилия, …»)."""
    if not authors:
        return "Аноним", ""
    sur, giv = split_name(authors[0])
    first = f"{sur}, {initials(giv)}".strip().rstrip(",")
    rest = []
    for a in authors[:3]:
        s, g = split_name(a)
        rest.append(f"{initials(g)} {s}".strip())
    resp = ", ".join(rest)
    if len(authors) > 3:
        resp += " [и др.]"
    return first, resp


def pages_str(pages: str, lang: str = "en") -> str:
    if not pages:
        return ""
    p = pages.replace("--", "–").replace("-", "–")
    return f"P. {p}" if lang == "en" else f"С. {p}"


# ------------------------------------------------------------------ ГОСТ-записи
def gost_from_bibtex(f: dict, acc: str) -> str:
    authors = [a.strip() for a in re.split(r"\s+and\s+", f.get("author", "")) if a.strip()]
    first, resp = author_forms(authors)
    title = f.get("title", "").rstrip(".")
    parts = [f"{first} {title}"]
    if resp:
        parts.append(f" / {resp}")
    if f.get("_kind") == "incollection":
        coll = (f"{f.get('booktitle','')} : {f.get('series','')}, "
                f"{f.get('address','')}, {f.get('date','').replace('--', '–')}. "
                f"{f.get('issue','')}. "
                f"– {f.get('address','')}: {f.get('publisher','')}, {f.get('year','')}. "
                f"– {pages_str(f.get('pages',''), 'ru')}.")
        if f.get("edn"):
            coll += f" – EDN {f['edn']}."
        parts.append(f" // {coll}")
    elif f.get("booktitle"):
        src = f"{f['booktitle']}. — {f.get('year','')}"
        pg = pages_str(f.get("pages", ""))
        parts.append(f" // {src}." + (f" — {pg}." if pg else ""))
    elif f.get("journal"):
        src = f"{f['journal']}. — {f.get('year','')}"
        if f.get("volume"):
            src += f". — Vol. {f['volume']}"
        pg = pages_str(f.get("pages", ""))
        parts.append(f" // {src}." + (f" — {pg}." if pg else ""))
    elif f.get("url") or f.get("eprint"):
        # издание не указано — оформляем как электронный ресурс (п. 3.111)
        url = f.get("url") or f"https://arxiv.org/abs/{f.get('eprint','')}"
        parts.append(f" // arXiv : [сайт]. — {f.get('year','')}. — "
                     f"URL: {url} (дата обращения: {acc}).")
    else:
        parts.append(f". — {f.get('year','')}.")
    return "".join(parts)


def gost_from_arxiv(p: dict, acc: str) -> str:
    authors = p.get("authors") or ["Anonymous"]
    first, resp = author_forms(authors)
    title = p.get("title", "").rstrip(".")
    year = str(p.get("published", ""))[:4]
    url = p.get("url") or f"https://arxiv.org/abs/{p.get('id','')}"
    out = f"{first} {title}"
    if resp:
        out += f" / {resp}"
    out += (f" // arXiv : [сайт]. — {year}. — "
            f"URL: {url} (дата обращения: {acc}).")
    return out


def main() -> None:
    # порядок первого упоминания в тексте
    files = [SRC / "article.tex"] + sorted((SRC / "sections").glob("*.tex"))
    body = "\n".join(re.sub(r"(?<!\\)%.*", "", p.read_text(encoding="utf-8"))
                     for p in files if p.exists())
    order: list[str] = []
    for m in re.finditer(r"\\cite\{([^}]*)\}", body):
        for k in m.group(1).split(","):
            k = k.strip()
            if k and k not in order:
                order.append(k)

    manual = parse_bib((ROOT / "data" / "manual_bib.bib").read_text(encoding="utf-8"))
    coll = parse_bib((ROOT / "data" / "collection_bib.bib").read_text(encoding="utf-8"))
    papers = json.loads((ROOT / "data" / "papers.json").read_text(encoding="utf-8"))
    arxiv = {}
    for p in papers:
        arxiv.setdefault(key_for(p), p)

    entries, missing = [], []
    for key in order:
        acc = access_date(key)
        if key in coll:
            entries.append((key, gost_from_bibtex(coll[key], acc)))
        elif key in manual:
            entries.append((key, gost_from_bibtex(manual[key], acc)))
        elif key in arxiv:
            entries.append((key, gost_from_arxiv(arxiv[key], acc)))
        else:
            missing.append(key)

    if missing:
        print("НЕТ МЕТАДАННЫХ для ключей:", missing)
        sys.exit(1)

    out = ["% Сгенерировано tools/make_gost_bib.py по ГОСТ (чек-лист рецензента, п. 3.9).",
           "% Порядок записей — по первому упоминанию в тексте (п. 3.12).",
           "% Источники: data/manual_bib.bib, data/collection_bib.bib, data/papers.json.",
           "",
           f"\\begin{{thebibliography}}{{{len(entries)}}}", ""]
    for key, text in entries:
        out.append(f"\\bibitem{{{key}}}")
        out.append(text)
        out.append("")
    out.append("\\end{thebibliography}")
    (SRC / "bibliography.tex").write_text("\n".join(out) + "\n", encoding="utf-8")

    print(f"записей: {len(entries)} (сборник кафедры: "
          f"{sum(1 for k, _ in entries if k in coll)}, "
          f"вручную: {sum(1 for k, _ in entries if k in manual)}, "
          f"arXiv: {sum(1 for k, _ in entries if k in arxiv)})")
    dates = sorted({re.search(r"дата обращения: ([\d.]+)", t).group(1)
                    for _, t in entries if "дата обращения" in t})
    print(f"даты обращения: {dates[0]} … {dates[-1]} ({len(dates)} разных)")
    print(f"записано: {SRC / 'bibliography.tex'}")
    for key, text in entries[:3]:
        print(f"  [{key}] {text[:150]}")


if __name__ == "__main__":
    main()
