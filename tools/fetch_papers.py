# -*- coding: utf-8 -*-
"""Сбор свежих статей по теме из arXiv (для раздела Related Works).

Запуск: python3 tools/fetch_papers.py
Результат: data/papers.json + консольная сводка.
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NS = {'a': 'http://www.w3.org/2005/Atom', 'arxiv': 'http://arxiv.org/schemas/atom'}

QUERIES = [
    'all:"AI-generated image detection"',
    'all:"synthetic image detection"',
    'all:"generated image detection" AND all:generalization',
    'all:"vision-language model" AND all:"generated image detection"',
    'all:"multimodal large language model" AND all:deepfake',
    'all:GenImage AND all:benchmark',
    'all:CLIP AND all:"synthetic images" AND all:detection',
    'all:"AIGC detection" AND all:robustness',
    'all:"image provenance" AND all:"generative models"',
    'all:"frequency artifacts" AND all:"GAN detection"',
    'all:"attribution" AND all:"generative model" AND all:image',
    'all:"deepfake detection" AND all:"in-the-wild"',
    'all:"watermarking" AND all:"AI-generated images"',
    'all:"synthetic image" AND all:"social media" AND all:detection',
]


def query(q: str, max_results: int = 25) -> list[dict]:
    url = ('https://export.arxiv.org/api/query?' + urllib.parse.urlencode({
        'search_query': q,
        'start': 0,
        'max_results': max_results,
        'sortBy': 'submittedDate',
        'sortOrder': 'descending',
    }))
    with urllib.request.urlopen(url, timeout=60) as fh:
        root = ET.parse(fh).getroot()
    out = []
    for entry in root.findall('a:entry', NS):
        summary = ' '.join(entry.find('a:summary', NS).text.split())
        if 'withdrawn' in summary.lower()[:200]:
            continue
        raw_id = entry.find('a:id', NS).text.strip().split('/abs/')[-1]
        cat = entry.find('arxiv:primary_category', NS)
        out.append({
            'id': raw_id.split('v')[0],
            'title': ' '.join(entry.find('a:title', NS).text.split()),
            'authors': [a.find('a:name', NS).text for a in entry.findall('a:author', NS)],
            'published': entry.find('a:published', NS).text[:10],
            'updated': entry.find('a:updated', NS).text[:10],
            'primary': cat.get('term') if cat is not None else '',
            'categories': [c.get('term') for c in entry.findall('a:category', NS)],
            'abstract': summary,
            'url': f'https://arxiv.org/abs/{raw_id}',
            'query': q,
        })
    return out


def main() -> None:
    seen: dict[str, dict] = {}
    for i, q in enumerate(QUERIES):
        try:
            found = query(q)
        except Exception as exc:  # noqa: BLE001
            print(f'!! {q}: {exc}')
            continue
        fresh = 0
        for paper in found:
            if paper['id'] not in seen:
                seen[paper['id']] = paper
                fresh += 1
        print(f'[{i + 1}/{len(QUERIES)}] {q}: получено {len(found)}, новых {fresh}')
        time.sleep(3.5)
    papers = sorted(seen.values(), key=lambda p: p['published'], reverse=True)
    out = ROOT / 'data' / 'papers.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(papers, ensure_ascii=False, indent=1))
    print(f'\nвсего уникальных статей: {len(papers)} → {out}')
    for p in papers:
        print(f"{p['published']}  {p['id']:<12} {p['title'][:95]}")


if __name__ == '__main__':
    main()
