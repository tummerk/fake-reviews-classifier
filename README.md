# Fake Review Classifier

Классификатор фейковых отзывов на классическом ML. Английские отзывы, TF-IDF + сравнение нескольких моделей, CLI для инференса.

## Задача

По тексту отзыва определить, является ли он **настоящим** (real) или **сгенерированным/фейковым** (fake). Бинарная классификация на датасете Fake Reviews Dataset (Salminen et al., 2022): ~40k отзывов, 50/50 сбалансировано — настоящие отзывы Amazon + сгенерированные GPT-2. Источники: [OSF (первоисточник)](https://osf.io/tyue9/) или [Kaggle](https://www.kaggle.com/datasets/sbhatti/fake-reviews-dataset).

## Подход

- **Признаки:** TF-IDF (1–2-граммы, `max_features=50000`, `sublinear_tf=True`, English stop-words)
- **Алгоритмы (сравниваются):** `LogisticRegression`, `MultinomialNB`, `ComplementNB`, `LinearSVC` (с калибровкой для вероятностей), `LightGBM`
- **Валидация:** 5-fold StratifiedKFold на train, выбор по F1
- **Артефакт:** один `.pkl` (joblib) с vectorizer + модель + label map

## Установка

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
pip install -e . --no-deps
```

## Использование

### 1. Скачать данные и подготовить сплиты

Самый простой способ — прямая ссылка OSF (без регистрации): скачайте CSV по адресу https://osf.io/download/3vds7/ и положите его в `data/raw/`. Альтернатива — Kaggle API: положите токен в `~/.kaggle/kaggle.json` (инструкция: https://github.com/Kaggle/kaggle-api#api-credentials), тогда скрипт скачает датасет сам.

```bash
python scripts/download_data.py
```

Создаст `data/processed/train.csv` и `data/processed/test.csv` со стратифицированным разбиением 80/20. Если сплиты уже есть, скрипт ничего не делает (пересоздать: `--force`).

### 2. Обучить и сравнить модели

```bash
python scripts/train.py
```

Что произойдёт:
- 5-fold CV каждой модели на train
- Запись результатов в `reports/comparison.csv` + bar-chart в `reports/figures/comparison.png`
- Дообучение лучшей модели на полном train
- Метрики на holdout test → `reports/test_metrics.json`
- Confusion matrix → `reports/figures/confusion.png`
- Сохранение лучшей модели в `models/best_model.pkl`

### 3. Инференс одного отзыва

```bash
python -m fake_reviews.predict "this product is amazing, highly recommend!"
```

Вывод в stdout (JSON):
```json
{
  "text": "this product is amazing, highly recommend!",
  "label": "real",
  "probability_fake": 0.123,
  "probability_real": 0.877
}
```

### 4. Инференс батча из CSV

```bash
python -m fake_reviews.predict --file reviews.csv --out predictions.csv
```

CSV должен содержать колонку `text`. Прогнозы (`label`, `probability_fake`) пишутся в `predictions.csv`.

### 5. Оценка на тесте

```bash
python scripts/evaluate.py
```

Печатает accuracy / precision / recall / F1 / ROC-AUC + `classification_report` и сохраняет confusion matrix.

### 6. Тесты

```bash
pytest -q
```

## Структура проекта

```
fake_reviews/
├── data/
│   ├── raw/           # скачанный датасет (в .gitignore)
│   └── processed/     # train.csv / test.csv
├── fake_reviews/
│   ├── config.py      # пути и гиперпараметры
│   ├── data.py        # скачивание, парсинг, split
│   ├── preprocess.py  # clean_text
│   ├── features.py    # TF-IDF
│   ├── models.py      # get_models(), predict_proba_safe()
│   ├── train.py       # compare_all_models(), train_and_select()
│   └── predict.py     # load_model, predict_single, CLI
├── scripts/
│   ├── download_data.py
│   ├── train.py
│   └── evaluate.py
├── models/            # best_model.pkl (в .gitignore)
├── reports/           # comparison.csv, test_metrics.json, figures/
├── tests/             # pytest
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Метрики

Сравнение моделей (5-fold CV на train, 32 345 отзывов), сортировка по F1:

| Модель          | Accuracy | Precision | Recall | F1     | ROC-AUC |
|-----------------|----------|-----------|--------|--------|---------|
| linear_svc      | 0.9004   | 0.9065    | 0.8928 | 0.8996 | 0.9645  |
| logreg          | 0.8857   | 0.8982    | 0.8700 | 0.8839 | 0.9544  |
| multinomial_nb  | 0.8820   | 0.8816    | 0.8826 | 0.8821 | 0.9554  |
| complement_nb   | 0.8820   | 0.8816    | 0.8826 | 0.8821 | 0.9554  |
| lightgbm        | 0.8692   | 0.8796    | 0.8554 | 0.8673 | 0.9473  |

Лучшая модель — **LinearSVC (калиброванный)**. Метрики на holdout-тесте (8 087 отзывов):

| Accuracy | Precision | Recall | F1     | ROC-AUC |
|----------|-----------|--------|--------|---------|
| 0.9105   | 0.9131    | 0.9072 | 0.9102 | 0.9704  |

Детали: `reports/comparison.csv`, `reports/test_metrics.json`, графики в `reports/figures/`.
