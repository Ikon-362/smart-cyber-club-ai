# Smart Cyber Club AI

Платформа для аналитики компьютерного клуба: загрузка тестовых видеозаписей, импорт данных Senet POS через CSV, Computer Vision и прогноз загрузки игровых ПК.

## Статус

Это стартовая реализация. Интеграция с Senet построена только на CSV: публичный API Senet не предполагается. Данные для ML-baseline генерируются синтетически и не отражают реальные показатели клуба.

## Структура

```text
backend/                 FastAPI API
computer_vision/         интерфейсы для обработки тестовых видеозаписей
database/                SQL-схема и миграции
frontend/                заготовка панели администратора
integration/senet/       CSV-адаптер Senet POS
machine_learning/        данные, обучение, оценка и прогнозирование
docs/                    архитектура и решения
tests/                   API-тесты
```

## Быстрый запуск ML-baseline

Требуется Python 3.11+.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python machine_learning/scripts/train.py
python machine_learning/scripts/predict.py --input machine_learning/data/generated/sample_inference.csv
```

`train.py` создаёт синтетический набор данных, обучает `XGBRegressor`, сохраняет модель и записывает вычисленные MAE, RMSE и R² в `machine_learning/artifacts/metrics.json`. Числа появляются только после локального обучения.

## Веб-панель и API

```bash
uvicorn backend.app.main:app --reload
```

Откройте `http://127.0.0.1:8000`. В панели можно обучить демонстрационную модель, проверить метрики и сделать одиночный или пакетный прогноз CSV. Данные обучения явно обозначены как синтетические.

API: `GET /health`, `GET /model/status`, `POST /model/train`, `POST /forecast`, `POST /model/predict/csv`.

## Senet CSV

Шаблон ожидаемых столбцов описан в [integration/senet/README.md](integration/senet/README.md). Перед импортом следует сопоставить выгрузку с реальными названиями полей Senet.
