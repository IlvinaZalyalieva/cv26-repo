#!/usr/bin/env bash
# Полная сборка набора данных: генерация правок -> искажения -> разметка -> карточка.
#
# Генерация нарезана на короткие процессы (по CHUNK кадров): на 8 ГБ ОЗУ длительный
# процесс диффузии постепенно уходит в swap и темп падает с 20 до 60 с/кадр,
# а свежий процесс снова работает быстро. Шаги идемпотентны — уже готовые файлы
# пропускаются, поэтому скрипт можно прерывать и перезапускать.
#
# Запуск: bash tools/build_dataset_all.sh   (CHUNK=15 bash tools/build_dataset_all.sh)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOG=logs/build_dataset_all.log
CHUNK=${CHUNK:-25}
mkdir -p logs
exec > >(tee -a "$LOG") 2>&1

gen_all() {
  local g="$1" i out
  for i in $(seq 1 60); do
    echo "--- $g, порция $i ($(date +%H:%M:%S)) ---"
    out=$($PY src/data/make_edits.py --generator "$g" --limit "$CHUNK" 2>&1 | tail -25)
    echo "$out"
    echo "$out" | grep -q "к обработке: 0" && return 0
  done
}

echo "=== $(date) старт сборки ==="
for g in lama sd15 sd2; do
  echo "=== генератор $g: $(date) ==="
  gen_all "$g"
done

echo "=== искажения: $(date) ==="
$PY src/data/degrade.py

echo "=== заметность правок: $(date) ==="
$PY src/data/measure_difficulty.py
$PY src/eval/lowlevel_cue.py

echo "=== разметка и метаданные: $(date) ==="
$PY src/data/build_dataset.py

echo "=== карточка данных: $(date) ==="
$PY src/data/make_card.py

echo "=== превью для статьи: $(date) ==="
$PY src/data/make_preview.py

echo "=== проверка целостности: $(date) ==="
$PY src/data/verify_dataset.py

echo "=== $(date) сборка завершена ==="
