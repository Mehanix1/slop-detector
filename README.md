# Детектор нейрослопа

## Окружение

Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0

## Установка и запуск

Установка зависимостей:

```bash
pip install -r requirements.txt
```

Файл `model.joblib` должен находиться в одной папке с `predict.py`.

Перед запуском необходимо скачать веса E5:

```bash
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-small')"
```

Запуск классификатора:

```bash
python predict.py --input input.jsonl --output predictions.csv
```

Входной файл — JSONL с полями `id` и `text`. Выходной файл — CSV со столбцами `id`, `score`, `pred`.

Внешние API не используются.

## Модель

Ансамбль из трёх классификаторов:

- TF-IDF + Logistic Regression — вес 0,7;
- CatBoost на статистических признаках — вес 0,2;
- Logistic Regression на эмбеддингах E5 — вес 0,1.

Порог классификации — 0,554006.

Код обучения и экспериментов находится в ноутбуке. Модели обучались только на train-выборке, полученной групповым разбиением.

Результаты экспериментов приведены в `metrics.csv`. Для оценки качества на независимых данных следует использовать метрики на test, поскольку полная публичная выборка содержит обучающие документы.