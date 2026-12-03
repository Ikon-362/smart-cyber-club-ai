# Smart Cyber Club AI

Панель управления компьютерным клубом с прогнозом загрузки игровых ПК, проверкой тестовых видеозаписей и анализом выгрузок Senet POS.

## Статус и ограничения

- Прогноз обучается на синтетических данных для демонстрации конвейера. Метрики не описывают реальный клуб.
- Тестовое видео обрабатывается OpenCV: кадры выборочно анализируются базовым HOG-детектором людей. Детекции людей не являются проверенными метками занятости ПК, особенно для сидящих игроков.
- Senet поддерживается через офлайн CSV. Импорт проверяет данные; при наличии `DATABASE_URL` сохраняет их в PostgreSQL с дедупликацией по `external_id`. Без настроенной БД возвращается только предварительный просмотр. Публичный API Senet не предполагается.

## Структура

```text
backend/                 FastAPI API
computer_vision/         интерфейсы для обработки тестовых видеозаписей
database/                SQL-схема и адаптер PostgreSQL
frontend/                панель управления и импорта данных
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

## Панель управления и API

```bash
uvicorn backend.app.main:app --reload
```

Откройте `http://127.0.0.1:8000`. В панели можно:

- обучить демонстрационную модель и проверить метрики;
- сделать одиночный или пакетный прогноз CSV;
- загрузить видео (до 250 МБ), выбрать код станции и интервал выборки, посмотреть детекции людей и показатели кадров;
- проверить CSV Senet, получить сводку сессий и посмотреть до 100 строк предварительного просмотра;
- скачать шаблон выгрузки Senet.

Загрузки обрабатываются во временных файлах. Видео удаляется после анализа. POS-сессии сохраняются только если настроен PostgreSQL.

Чтобы сохранять POS-сессии, создайте PostgreSQL базу, примените `database/schema.sql` и задайте `DATABASE_URL` в окружении процесса перед запуском API. Без этой переменной импорт работает в режиме предварительного просмотра.

API: `GET /health`, `GET /model/status`, `POST /model/train`, `POST /forecast`, `POST /model/predict/csv`, `POST /computer-vision/test-video`, `POST /senet/import`, `GET /senet/template.csv`.

## Senet CSV

Формат CSV описан в [integration/senet/README.md](integration/senet/README.md). Перед использованием необходимо сопоставить выгрузку с реальными названиями полей и часовым поясом Senet.
