const getElement = (id) => document.getElementById(id);

const updateMetrics = (metrics) => {
  getElement("mae").textContent = metrics?.mae?.toFixed(4) ?? "—";
  getElement("rmse").textContent = metrics?.rmse?.toFixed(4) ?? "—";
  getElement("r2").textContent = metrics?.r2?.toFixed(4) ?? "—";
};

const loadStatus = async () => {
  const response = await fetch("/model/status");
  const status = await response.json();
  const badge = getElement("modelBadge");
  if (status.trained) {
    badge.textContent = "Модель готова";
    badge.className = "badge ready";
    getElement("statusContent").textContent = `Файл: ${status.model_path}`;
  } else {
    badge.textContent = "Не обучена";
    badge.className = "badge missing";
    getElement("statusContent").textContent = "Нажмите «Обучить», чтобы создать демонстрационную модель.";
  }
  updateMetrics(status.metrics);
};

getElement("trainButton").addEventListener("click", async () => {
  const button = getElement("trainButton");
  button.disabled = true;
  button.textContent = "Обучение…";
  try {
    const response = await fetch("/model/train", { method: "POST" });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || "Ошибка обучения");
    getElement("statusContent").textContent = "Модель обучена на синтетических демонстрационных данных.";
    updateMetrics(result.metrics);
    await loadStatus();
  } catch (error) {
    getElement("statusContent").textContent = error.message;
  } finally {
    button.disabled = false;
    button.textContent = "Обучить XGBoost-модель";
  }
});

getElement("forecastForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const values = Object.fromEntries(new FormData(event.target));
  Object.keys(values).forEach((key) => { values[key] = Number(values[key]); });
  const response = await fetch("/forecast", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(values) });
  const result = await response.json();
  const output = getElement("forecastResult");
  output.textContent = response.ok ? `Ожидаемая загрузка: ${(result.predicted_occupancy_rate * 100).toFixed(1)}%` : result.detail;
});

const renderRows = (rows) => {
  const table = getElement("resultsTable");
  if (!rows.length) return;
  const columns = Object.keys(rows[0]);
  const headRow = document.createElement("tr");
  columns.forEach((column) => {
    const cell = document.createElement("th");
    cell.textContent = column;
    headRow.appendChild(cell);
  });
  const body = document.createElement("tbody");
  rows.forEach((row) => {
    const tableRow = document.createElement("tr");
    columns.forEach((column) => {
      const cell = document.createElement("td");
      cell.textContent = typeof row[column] === "number" ? row[column].toFixed(3) : row[column];
      tableRow.appendChild(cell);
    });
    body.appendChild(tableRow);
  });
  table.querySelector("thead").replaceChildren(headRow);
  table.querySelector("tbody").replaceWith(body);
};

getElement("uploadForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = getElement("csvFile").files[0];
  const output = getElement("uploadResult");
  if (!file) return;
  const formData = new FormData();
  formData.append("file", file);
  const response = await fetch("/model/predict/csv", { method: "POST", body: formData });
  const result = await response.json();
  output.textContent = response.ok ? `Обработано строк: ${result.count}` : result.detail;
  if (response.ok) renderRows(result.rows);
});

loadStatus().catch(() => { getElement("statusContent").textContent = "Не удалось соединиться с API."; });
