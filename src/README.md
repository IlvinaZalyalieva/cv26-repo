# Практическая реализация

Здесь размещается код экспериментальной части. Модули соответствуют разделам
статьи и этапам из `docs/PLAN.md`.

```
src/
  data/                       сборка набора данных
    common.py                 константы, пути, SEED = 42, утилиты (маски, phash)
    download_models.py        загрузка локальных генераторов + weights/manifest.json
    prepare.py                отбор подлинников (проверочная часть набора COCO val2017), маски, план правок
    make_edits.py             генерация правок: удаление (нейросеть заполнения LaMa), вставка (диффузионные модели Stable Diffusion 1.5 / 2)
    degrade.py                4 цепочки искажений канала распространения
    measure_difficulty.py     низкоуровневая заметность правки (страты трудности)
    rescue_edits.py           перепроверка готовых правок контролем качества
    rescue_rejected.py        перевод неудачных удалений во вставки
    fix_text_overlay.py       правка разметки после наложения текста
    dataset_loader.py         чтение набора и масок
    distorted_dataset.py      загрузка вариантов с искажениями
    logo_dataset.py           сверка с LOGO (leave-one-generator-out)
    build_dataset.py          COCO-разметка, metadata.csv, splits.json, stats.json
    verify_dataset.py         проверка целостности набора
    make_card.py              карточка данных (data/DATASET_CARD.md)
    make_preview.py           рисунки для статьи (превью набора, сетка искажений)
  models/                     компоненты метода
    clip_probe.py             линейный зонд / лёгкий декодер на плотных признаках CLIP
    siglip_probe.py           то же для SigLIP-SO400M
    crossmodal.py             кросс-модальное рассогласование (формулы 3–4 статьи)
    crossmodal_anomaly.py     детектор аномалий (расстояние Махаланобиса)
    qwen_caption.py           Qwen2.5-VL как региональный эксперт и оценщик искажений
  eval/
    lowlevel_cue.py           контроль: детектирует ли правку один низкоуровневый признак
```

Скрипты прогонов экспериментов лежат в корне `src/`: обучение (`train_clip.py`,
`train_siglip.py`, `train_logo.py`), тесты и протоколы (`test_clip.py`,
`test_siglip_distortions.py`, `test_crossmodal.py`, `test_distortions.py`,
`test_ablation.py`, `test_fusion.py`, `test_fusion_text.py`, `test_trufor.py`),
извлечение признаков (`extract_crossmodal.py`, `extract_trufor.py`),
построение описаний сцен (`generate_captions.py`), анализ объединения
(`analyze_fusion.py`) и достройка протоколов (`finish_experiments.py`).

## Воспроизведение набора данных

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python src/data/download_models.py      # веса генераторов (~4,5 ГБ)
.venv/bin/python src/data/prepare.py              # 500 подлинников + план правок
.venv/bin/python src/data/make_edits.py --generator sd15
.venv/bin/python src/data/make_edits.py --generator sd2
.venv/bin/python src/data/make_edits.py --generator lama
.venv/bin/python src/data/degrade.py              # 4 режима искажений
.venv/bin/python src/data/build_dataset.py        # COCO + метаданные + сплиты
.venv/bin/python src/data/make_card.py            # карточка данных
```

Полная сборка одной командой — `bash tools/build_dataset_all.sh`.

## Соглашения

- Всё считается локально на Apple Silicon (MPS), без обращений к коммерческим API.
- Фиксированные зёрна: генерация, разбиение, обучение (константа `SEED = 42`).
- Правка применяется строго по формуле (1) статьи: `x' = M ⊙ G(x, M, t) + (1 − M) ⊙ x`,
  поэтому область вне маски побитово совпадает с подлинным кадром.
- Версии моделей и библиотек фиксируются в `weights/manifest.json` (с контрольными
  суммами) и в `results/environment.json` каждого прогона.
- Результаты сохраняются в `results/<тег>/` вместе с командой запуска и метриками.
