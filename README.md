# Детектор нейрослопа

Проект Кирилла Ионко по курсу NLP в ЦУ

Работу удобнее смотреть в [ноутбуке](NLP_Slop_Kirill_Ionko.ipynb)
В нем сохранены таблицы, графики и выводы, для просмотра запускать обучение не нужно

[Отчет PDF](REPORT.pdf) · [Отчет Markdown](REPORT.md) · [Карточка данных](DATA_CARD.md) · [Доля LLM-текста в Common Crawl](cc_share.csv)

## Файлы проекта

Ноутбук читает данные из соседней папки `data/`, а готовые результаты из `results/`
Скрипты сбора корпуса, обучения и оценки лежат в `src/`
Для разметки новых документов используется `predict.py`

Данные и обученные веса доступны в [релизе для сдачи](https://github.com/nekirik/nlp-slop-detector/releases/tag/submission-2026-12-13)
Скрипт ниже скачает их, проверит SHA-256 и разложит по папкам
Две исходные модели Qwen он скачает из Hugging Face по закрепленным ревизиям

## Данные для ноутбука

```bash
git clone https://github.com/nekirik/nlp-slop-detector.git
cd nlp-slop-detector
python3 download_assets.py --data-only
pip install -r requirements-notebook.txt
```

После этого открыть `NLP_Slop_Kirill_Ionko.ipynb` из папки проекта
Для сохраненных расчетов GPU не нужна
Команда нового GPU-прогона в последней ячейке закомментирована

## Разметка новых текстов

Проверено на Linux, Python 3.11, H100 80 GB и CUDA 12.6
Для инференса достаточно GPU с 24 GB памяти и 16 GB RAM
На 4 113 документах public ранее измерено 257–337 секунд на H100

```bash
python3.11 -m venv .venv
.venv/bin/pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu126
.venv/bin/pip install -r requirements.txt
.venv/bin/python download_assets.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python predict.py --input data/sample_input.jsonl --output predictions.csv
```

На входе JSONL с полями `id` и `text`, на выходе CSV с колонками `id,score,pred`
Метка `1` означает LLM, метка `0` означает human
Чем выше `score`, тем сильнее сигнал LLM
Интернет используется при установке и скачивании весов, при разметке внешних API нет

## Проверка на public

```bash
.venv/bin/python -c "import pandas as pd; pd.read_parquet('data/public.parquet')[['id','text']].to_json('public.jsonl', orient='records', lines=True, force_ascii=False)"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python predict.py --input public.jsonl --output public_predictions.csv
.venv/bin/python evaluate.py --labels data/public.parquet --predictions public_predictions.csv
```

Финальные модели обучены на всем public, поэтому эти команды проверяют запуск
Для оценки качества в ноутбуке и отчете используются OOF-скоры

Команды обучения перечислены в [TRAINING.md](TRAINING.md)
Состав корпуса, источники и лицензии указаны в [DATA_CARD.md](DATA_CARD.md)

## Исходные модели Qwen

- [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/8faed761d45a263340a0528343f099c05c9a4323) скачивается в `models/qwen-base`
- [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) скачивается в `models/qwen-instruct`
