# -*- coding: utf-8 -*-
"""Сборка references.bib из data/papers.json.

Ключ: <фамилия первого автора><год><первое слово названия>.
Ручные записи (классика, отозванные исключения) лежат в data/manual_bib.bib
и дописываются в конец без изменений.

Запуск: python3 tools/make_bib.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_IDS = {
    '2512.23374',  # NeXT-IMDL — статья отозвана авторами (withdrawn 2026-03-25)
}

TRANSLIT = {
    'а': 'a', 'б': 'b', 'в': 'v', 'г': 'g', 'д': 'd', 'е': 'e', 'ё': 'e', 'ж': 'zh', 'з': 'z',
    'и': 'i', 'й': 'i', 'к': 'k', 'л': 'l', 'м': 'm', 'н': 'n', 'о': 'o', 'п': 'p', 'р': 'r',
    'с': 's', 'т': 't', 'у': 'u', 'ф': 'f', 'х': 'h', 'ц': 'c', 'ч': 'ch', 'ш': 'sh', 'щ': 'sch',
    'ъ': '', 'ы': 'y', 'ь': '', 'э': 'e', 'ю': 'yu', 'я': 'ya', ' ': '', '-': '',
}


def translit(text: str) -> str:
    return ''.join(TRANSLIT.get(ch.lower(), ch) for ch in text)


def clean(text: str) -> str:
    return re.sub(r'[^A-Za-z0-9]', '', text)


def key_for(paper: dict) -> str:
    authors = paper.get('authors') or ['anonymous']
    first = authors[0]
    last = first.split()[-1] if ' ' in first else first
    last = translit(last) if any(ch in TRANSLIT for ch in last.lower()) else last
    year = str(paper.get('published', ''))[:4]
    words = [w for w in re.findall(r'[A-Za-zА-Яа-я]+', paper.get('title', '')) if len(w) > 2]
    first_word = words[0] if words else 'paper'
    return f'{clean(last).lower()}{year}{translit(first_word).lower()}'[:40]


def bib_entry(paper: dict) -> str:
    authors = ' and '.join(paper.get('authors') or ['Anonymous'])
    year = str(paper.get('published', ''))[:4]
    fields = [
        ('title', paper.get('title', '').replace('&', r'\&')),
        ('author', authors),
        ('year', year),
    ]
    if paper.get('id', '').count('.') == 1 and paper['id'][:2].isdigit():
        fields.append(('eprint', paper['id']))
        fields.append(('archivePrefix', 'arXiv'))
        if paper.get('primary'):
            fields.append(('primaryClass', paper['primary']))
    fields.append(('url', paper.get('url', '')))
    note = (paper.get('abstract') or '')[:220].replace('\n', ' ')
    if note:
        fields.append(('note', note.replace('&', r'\&') + '…'))
    body = ',\n  '.join(f'{k} = {{{v}}}' for k, v in fields if v)
    return f'@article{{{key_for(paper)},\n  {body}\n}}\n'


def main() -> None:
    papers = json.loads((ROOT / 'data' / 'papers.json').read_text())
    entries, seen = [], set()
    for paper in papers:
        if paper['id'] in SKIP_IDS:
            continue
        key = key_for(paper)
        if key in seen:
            key = f"{key}b"
        seen.add(key)
        entries.append(bib_entry(paper))
    manual = ROOT / 'data' / 'manual_bib.bib'
    if manual.is_file():
        entries.append('\n% ---------- проверенные вручную записи ----------\n')
        entries.append(manual.read_text())
    out = ROOT / 'article' / 'references.bib'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('% Сгенерировано tools/make_bib.py из data/papers.json\n'
                   '% Не редактировать вручную: правки вносятся в data/manual_bib.bib\n\n'
                   + '\n'.join(entries))
    print(f'записей: {len(entries) - 1} → {out}')


if __name__ == '__main__':
    main()
