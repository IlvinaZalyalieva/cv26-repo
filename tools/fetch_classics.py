# -*- coding: utf-8 -*-
"""Догрузка классических/базовых работ по теме (по названиям).

Запуск: python3 tools/fetch_classics.py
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

TITLES = [
    'GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image',
    'DIRE for Diffusion-Generated Image Detection',
    'Towards Universal Fake Image Detectors that Generalize Across Generative Models',
    'NPR: Normalized Pixel Difference for Generated Image Detection',
    'AIDE: Attribution-Based Hierarchical Model for AI-Generated Image Detection',
    'CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images',
    'CNN-Generated Images Are Surprisingly Easy to Spot',
    'Leveraging Frequency Analysis for Deep Fake Image Recognition',
    'Synthbuster: Towards Detection of Diffusion Model Generated Images',
    'Chameleon: A Benchmark for Generalizable Detection of AI-Generated Images',
    'AntifakePrompt: Prompt-Tuned Vision-Language Models are Fake Image Detectors',
    'MMFakeBench: A Mixed-Source Multimodal Misinformation Detection Benchmark',
    'LOKI: A Comprehensive Synthetic Data Detection Benchmark',
    'Community Forensics: Using Thousands of Generators to Train Fake Image Detectors',
    'Deepfake-Eval-2024: A Multi-Modal In-the-Wild Benchmark of Deepfakes',
    'The Age of Synthetic Realities: Challenges, Opportunities, and the Road Ahead',
    'AIGC Detection: A Survey',
    'Rethinking the Detection of AI-Generated Images in the Wild',
    'SIDBench: A Benchmark for Synthetic Image Detection',
    'Artifact or Authenticity? A Survey on AI-Generated Image Detection',
]


def query(q: str, max_results: int = 3) -> list[dict]:
    url = ('https://export.arxiv.org/api/query?' + urllib.parse.urlencode({
        'search_query': f'ti:"{q}"',
        'start': 0,
        'max_results': max_results,
        'sortBy': 'relevance',
    }))
    with urllib.request.urlopen(url, timeout=60) as fh:
        root = ET.parse(fh).getroot()
    out = []
    for entry in root.findall('a:entry', NS):
        summary = ' '.join(entry.find('a:summary', NS).text.split())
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
            'query': f'ti:{q}',
        })
    return out


def main() -> None:
    path = ROOT / 'data' / 'papers.json'
    papers = json.loads(path.read_text())
    seen = {p['id'] for p in papers}
    for i, title in enumerate(TITLES):
        try:
            found = query(title)
        except Exception as exc:  # noqa: BLE001
            print(f'!! {title}: {exc}')
            continue
        added = 0
        for paper in found:
            if paper['id'] not in seen:
                papers.append(paper)
                seen.add(paper['id'])
                added += 1
                print(f"  + {paper['published']} {paper['id']} {paper['title'][:80]}")
        if not added:
            print(f'  = {title[:60]}: ничего нового')
        time.sleep(3.5)
    papers.sort(key=lambda p: p['published'], reverse=True)
    path.write_text(json.dumps(papers, ensure_ascii=False, indent=1))
    print(f'\nвсего статей: {len(papers)}')


if __name__ == '__main__':
    main()
