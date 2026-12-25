"""Проверка: восстанавливаются ли метаданные всех записей bibliography.tex.

Сопоставляет ключи \\bibitem из bibliography.tex с источниками метаданных:
data/manual_bib.bib (проверенные вручную) и data/papers.json (arXiv API).
Печатает ключи, для которых метаданные не найдены.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from make_bib import key_for  # noqa: E402

bib = (ROOT / "bibliography.tex").read_text(encoding="utf-8")
keys = re.findall(r"\\bibitem\{([^}]*)\}", bib)
manual = (ROOT / "data" / "manual_bib.bib").read_text(encoding="utf-8")
manual_keys = set(re.findall(r"@\w+\{([^,]*),", manual))
papers = json.loads((ROOT / "data" / "papers.json").read_text(encoding="utf-8"))
by_key = {}
for p in papers:
    by_key.setdefault(key_for(p), p)

print(f"записей в bibliography.tex: {len(keys)}")
print(f"в manual_bib.bib: {len(manual_keys)}, в papers.json: {len(papers)}")
missing = [k for k in keys if k not in manual_keys and k not in by_key]
print(f"\nне найдено метаданных: {len(missing)}")
for k in missing:
    print("  -", k)
found_manual = [k for k in keys if k in manual_keys]
print(f"\nиз manual_bib.bib: {len(found_manual)} -> {found_manual}")
print(f"из papers.json: {len(keys) - len(missing) - len(found_manual)}")
