# -*- coding: utf-8 -*-
"""Догрузка базовых работ: по известным arXiv id + через Semantic Scholar.

Запуск: python3 tools/fetch_basics.py
Дописывает найденное в data/papers.json.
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
UA = {'User-Agent': 'cv-course-article/1.0 (student research)'}

KNOWN_IDS = [
    '2306.08571',  # GenImage
    '2303.09295',  # DIRE
    '2302.10174',  # UnivFD
    '2312.10461',  # NPR
    '2007.09355',  # F3-Net
    '1912.11035',  # CNNDetection
]

S2_TITLES = [
    'AntifakePrompt: Prompt-Tuned Vision-Language Models are Fake Image Detectors',
    'MMFakeBench: A Mixed-Source Multimodal Misinformation Detection Benchmark',
    'LOKI: A Comprehensive Synthetic Data Detection Benchmark using Large Multimodal Models',
    'Community Forensics: Using Thousands of Generators to Train Fake Image Detectors',
    'Deepfake-Eval-2024: A Multi-Modal In-the-Wild Benchmark of Deepfakes',
    'Synthbuster: Towards Detection of Diffusion Model Generated Images',
    'Chameleon: A Benchmark for Generalizable Detection of AI-Generated Images',
    'SIDBench: A Benchmark for Synthetic Image Detection',
    'The Age of Synthetic Realities: Challenges, Opportunities, and the Road Ahead',
]


def from_arxiv_ids(ids: list[str]) -> list[dict]:
    url = 'https://export.arxiv.org/api/query?' + urllib.parse.urlencode(
        {'id_list': ','.join(ids), 'max_results': len(ids)})
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as fh:
        root = ET.parse(fh).getroot()
    out = []
    for entry in root.findall('a:entry', NS):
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
            'abstract': ' '.join(entry.find('a:summary', NS).text.split()),
            'url': f'https://arxiv.org/abs/{raw_id}',
            'query': 'id_list',
        })
    return out


def from_s2(title: str) -> list[dict]:
    url = 'https://api.semanticscholar.org/graph/v1/paper/search?' + urllib.parse.urlencode({
        'query': title,
        'limit': 3,
        'fields': 'title,authors,year,externalIds,abstract,venue,publicationVenue',
    })
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as fh:
        data = json.load(fh)
    out = []
    for item in data.get('data', []):
        ext = item.get('externalIds') or {}
        out.append({
            'id': ext.get('ArXiv') or (ext.get('DOI') or item.get('paperId', ''))[:20],
            'title': item.get('title', ''),
            'authors': [a['name'] for a in item.get('authors', [])],
            'published': f"{item.get('year', '')}-01-01",
            'updated': f"{item.get('year', '')}-01-01",
            'primary': (item.get('venue') or ''),
            'categories': [item.get('venue') or ''],
            'abstract': (item.get('abstract') or '')[:1200],
            'url': (f"https://arxiv.org/abs/{ext['ArXiv']}" if ext.get('ArXiv')
                    else f"https://www.semanticscholar.org/paper/{item.get('paperId')}"),
            'query': 'semantic-scholar',
            's2_id': item.get('paperId'),
        })
    return out


def main() -> None:
    path = ROOT / 'data' / 'papers.json'
    papers = json.loads(path.read_text())
    seen = {p['id'] for p in papers}

    for paper in from_arxiv_ids(KNOWN_IDS):
        if paper['id'] not in seen:
            papers.append(paper)
            seen.add(paper['id'])
            print(f"  + {paper['published']} {paper['id']} {paper['title'][:80]}")
    time.sleep(2)

    for title in S2_TITLES:
        try:
            found = from_s2(title)
        except Exception as exc:  # noqa: BLE001
            print(f'!! {title[:50]}: {exc}')
            time.sleep(4)
            continue
        for paper in found[:1]:
            if paper['id'] not in seen:
                papers.append(paper)
                seen.add(paper['id'])
                print(f"  + {paper['published'][:4]} {paper['id']:<24} {paper['title'][:70]}")
        time.sleep(1.5)

    papers.sort(key=lambda p: p['published'], reverse=True)
    path.write_text(json.dumps(papers, ensure_ascii=False, indent=1))
    print(f'\nвсего статей: {len(papers)}')


if __name__ == '__main__':
    main()
