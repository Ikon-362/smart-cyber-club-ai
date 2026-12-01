# Senet CSV adapter

Поддерживается офлайн-импорт CSV без обращения к Senet API. Минимальный формат:

```csv
external_id,station_code,started_at,ended_at,amount
session-001,PC-01,2026-01-15T10:00:00+00:00,2026-01-15T12:00:00+00:00,1500.00
```

Поле `external_id` используется для дедупликации. Адаптер не делает предположений о реальном API Senet.
