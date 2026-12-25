#!/usr/bin/env bash
# Сборка PDF статьи (шаблон МИСиС). Использует tectonic (предпочтительно) или xelatex.
# article.tex лежит в корне репозитория, поэтому сборка запускается оттуда.
set -euo pipefail
cd "$(dirname "$0")/.."

if command -v tectonic >/dev/null 2>&1; then
    echo "== tectonic"
    tectonic -X compile article.tex --keep-logs
elif command -v xelatex >/dev/null 2>&1; then
    echo "== xelatex"
    xelatex -interaction=nonstopmode article.tex >/dev/null
    xelatex -interaction=nonstopmode article.tex >/dev/null
else
    echo "Нет ни tectonic, ни xelatex." >&2
    echo "Установить: brew install tectonic" >&2
    exit 1
fi
echo "готово: article.pdf"
