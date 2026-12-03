# Архитектура

```text
Senet CSV -> integration/senet -> PostgreSQL (if configured) -> FastAPI
тестовые видео -> computer_vision -> frame observations in FastAPI
synthetic occupancy data -> machine_learning -> FastAPI -> frontend
```

- `integration/senet` валидирует и нормализует CSV-выгрузку POS, возвращает сводку и ограниченный предварительный просмотр, а при наличии `DATABASE_URL` сохраняет сессии в `pos_sessions`.
- `computer_vision` выборочно читает кадры тестового видео и запускает базовый HOG-детектор людей; он не формирует подтверждённые метки занятости.
- `machine_learning` обучает прогноз загрузки на временных и календарных признаках.
- `backend` выдаёт состояние сервиса и прогнозы для панели.

PostgreSQL является целевой БД. В репозитории приведена SQL-схема; автоматический запуск БД и миграции ещё не настроены.
