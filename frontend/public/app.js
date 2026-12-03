const getElement = (id) => document.getElementById(id);

const formatNumber = (value, digits = 2) => {
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(digits) : "—";
};

const requestJson = async (url, options = {}) => {
  const response = await fetch(url, options);
  let result;
  try {
    result = await response.json();
  } catch {
    throw new Error(`Сервер вернул ответ ${response.status} без JSON.`);
  }
  if (!response.ok) throw new Error(result.detail || "Не удалось выполнить запрос.");
  return result;
};

const updateMetrics = (metrics) => {
  getElement("mae").textContent = formatNumber(metrics?.mae, 4);
  getElement("rmse").textContent = formatNumber(metrics?.rmse, 4);
  getElement("r2").textContent = formatNumber(metrics?.r2, 4);
};

const loadStatus = async () => {
  const status = await requestJson("/model/status");
  const badge = getElement("modelBadge");
  if (status.trained) {
    badge.textContent = "Модель готова";
    badge.className = "badge ready";
    getElement("statusContent").textContent = `Файл: ${status.model_path}`;
  } else {
    badge.textContent = "Не обучена";
    badge.className = "badge missing";
    getElement("statusContent").textContent = "Запустите обучение, чтобы включить прогнозы.";
  }
  updateMetrics(status.metrics);
};

const renderRows = (tableId, rows, emptyMessage = "Нет данных") => {
  const table = getElement(tableId);
  const head = table.querySelector("thead");
  const body = table.querySelector("tbody");
  if (!rows.length) {
    head.replaceChildren();
    const row = document.createElement("tr");
    const cell = document.createElement("td");
    cell.textContent = emptyMessage;
    row.appendChild(cell);
    body.replaceChildren(row);
    return;
  }

  const columns = Object.keys(rows[0]);
  const headRow = document.createElement("tr");
  columns.forEach((column) => {
    const cell = document.createElement("th");
    cell.textContent = column;
    headRow.appendChild(cell);
  });
  const bodyRows = rows.map((row) => {
    const tableRow = document.createElement("tr");
    columns.forEach((column) => {
      const cell = document.createElement("td");
      const value = row[column];
      cell.textContent = typeof value === "number" ? formatNumber(value, 3) : String(value ?? "—");
      tableRow.appendChild(cell);
    });
    return tableRow;
  });
  head.replaceChildren(headRow);
  body.replaceChildren(...bodyRows);
};

const setBusy = (button, busyText, normalText, busy) => {
  button.disabled = busy;
  button.textContent = busy ? busyText : normalText;
};

getElement("trainButton").addEventListener("click", async () => {
  const button = getElement("trainButton");
  setBusy(button, "Обучение…", "Обучить XGBoost-модель", true);
  try {
    const result = await requestJson("/model/train", { method: "POST" });
    getElement("statusContent").textContent = "Модель обучена на синтетических демонстрационных данных.";
    updateMetrics(result.metrics);
    await loadStatus();
  } catch (error) {
    getElement("statusContent").textContent = error.message;
  } finally {
    setBusy(button, "Обучение…", "Обучить XGBoost-модель", false);
  }
});

getElement("forecastForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const output = getElement("forecastResult");
  output.textContent = "Рассчитываем…";
  const values = Object.fromEntries(new FormData(event.target));
  Object.keys(values).forEach((key) => { values[key] = Number(values[key]); });
  try {
    const result = await requestJson("/forecast", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(values),
    });
    output.textContent = `Ожидаемая загрузка: ${(result.predicted_occupancy_rate * 100).toFixed(1)}%`;
  } catch (error) {
    output.textContent = error.message;
  }
});

getElement("uploadForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = getElement("csvFile").files[0];
  const output = getElement("uploadResult");
  if (!file) return;
  const button = event.currentTarget.querySelector("button[type=submit]");
  const formData = new FormData();
  formData.append("file", file);
  output.textContent = "Обрабатываем CSV…";
  setBusy(button, "Обработка…", "Загрузить и спрогнозировать", true);
  try {
    const result = await requestJson("/model/predict/csv", { method: "POST", body: formData });
    output.textContent = `Обработано строк: ${result.count}`;
    renderRows("resultsTable", result.rows);
  } catch (error) {
    output.textContent = error.message;
  } finally {
    setBusy(button, "Обработка…", "Загрузить и спрогнозировать", false);
  }
});

getElement("senetForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = getElement("senetFile").files[0];
  const output = getElement("senetResult");
  if (!file) return;
  const button = event.currentTarget.querySelector("button[type=submit]");
  const formData = new FormData();
  formData.append("file", file);
  output.textContent = "Проверяем выгрузку Senet…";
  setBusy(button, "Проверка…", "Проверить CSV Senet", true);
  try {
    const result = await requestJson("/senet/import", { method: "POST", body: formData });
    const summary = result.summary;
    const previewLabel = result.truncated ? `Показаны первые ${result.preview_count} строк.` : `Показаны все ${result.preview_count} строк.`;
    const storageMessage = result.persisted
      ? `Сохранено новых: ${result.inserted}; уже были в базе: ${result.already_present}.`
      : "Предварительный просмотр: настройте DATABASE_URL и примените database/schema.sql для сохранения.";
    output.textContent = [
      `Сессий: ${summary.session_count}`,
      `Сумма amount: ${formatNumber(summary.revenue)}`,
      `Средняя длительность: ${formatNumber(summary.average_session_minutes)} мин`,
      `Станций: ${summary.station_count}`,
      `Период: ${summary.period_start || "—"} — ${summary.period_end || "—"}`,
      `${previewLabel} ${storageMessage}`,
    ].join("\n");
    renderRows("senetTable", result.rows, "CSV не содержит сессий");
  } catch (error) {
    output.textContent = error.message;
    renderRows("senetTable", [], "Исправьте CSV и повторите проверку");
  } finally {
    setBusy(button, "Проверка…", "Проверить CSV Senet", false);
  }
});

getElement("videoForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = getElement("videoFile").files[0];
  const output = getElement("videoResult");
  if (!file) return;
  const button = event.currentTarget.querySelector("button[type=submit]");
  const formData = new FormData();
  formData.append("file", file);
  formData.append("station_code", getElement("stationCode").value.trim());
  formData.append("sample_interval_seconds", getElement("sampleInterval").value);
  output.textContent = "Видео анализируется на сервере…";
  setBusy(button, "Анализ…", "Проверить тестовое видео", true);
  try {
    const result = await requestJson("/computer-vision/test-video", { method: "POST", body: formData });
    const duration = result.duration_seconds == null ? "не определена" : `${formatNumber(result.duration_seconds)} сек`;
    output.textContent = [
      `Детектор: ${result.detector}`,
      `Кадров: ${result.frame_count}; выборок: ${result.sampled_frames}; длительность: ${duration}.`,
      `Срабатываний детектора: ${result.person_detections}; максимум в кадре: ${result.peak_people_in_frame}.`,
      "Это проверка видео и базовые детекции людей. Метки занятости ПК не создаются.",
      ...result.warnings,
    ].join("\n");
    renderRows("videoTable", result.observations, "Кадры для анализа не найдены");
  } catch (error) {
    output.textContent = error.message;
    renderRows("videoTable", [], "Проверьте видео и повторите анализ");
  } finally {
    setBusy(button, "Анализ…", "Проверить тестовое видео", false);
  }
});

loadStatus().catch(() => {
  getElement("modelBadge").textContent = "API недоступен";
  getElement("modelBadge").className = "badge missing";
  getElement("statusContent").textContent = "Не удалось соединиться с API.";
});
