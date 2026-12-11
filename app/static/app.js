const byId = (id) => document.getElementById(id);

async function api(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) {
    throw new Error(typeof data.detail === "string" ? data.detail : `HTTP ${response.status}`);
  }
  return data;
}

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

let sourceRequest = 0;
async function showSource(path, line, selectGraph = true, revision) {
  const request = ++sourceRequest;
  const heading = byId("source-path");
  const code = byId("source-code");
  const pages = byId("source-pages");
  heading.textContent = "Загрузка исходника…";
  code.replaceChildren();
  pages.replaceChildren();
  try {
    const params = new URLSearchParams({path, line});
    if (revision) params.set("revision", revision);
    const source = await api(`/api/source?${params}`);
    if (request !== sourceRequest) return;
    heading.textContent = `${source.path}:${line}`;
    if (selectGraph) selectGraphSource(path, line);
    source.lines.forEach((text, index) => {
      const number = source.start_line + index;
      const row = element("div", undefined, number === Number(line) ? "source-row selected" : "source-row");
      row.append(element("span", number, "line-number"), element("span", text));
      code.append(row);
    });
    const selected = code.querySelector(".selected");
    if (selected) code.scrollTop = Math.max(0, selected.offsetTop - code.offsetTop - code.clientHeight / 3);
    const previous = Math.max(1, source.start_line - 80);
    if (source.start_line > 1) {
      pages.append(sourceButton(path, previous, "Предыдущие строки", false, source.revision));
    }
    if (source.end_line < source.total_lines) {
      pages.append(sourceButton(path, source.end_line + 1, "Следующие строки", false, source.revision));
    }
  } catch (error) {
    if (request === sourceRequest) heading.textContent = error.message;
  }
}

let statusTimer;
async function refreshStatus() {
  clearTimeout(statusTimer);
  const button = byId("index-project");
  try {
    const status = await api("/api/status");
    const labels = {
      idle: "Проект не проиндексирован",
      ready: `Индекс готов: ${status.processed ?? status.total ?? 0} файлов · ${status.semantic ? "гибридный поиск" : "полнотекстовый поиск"}`,
      indexing: status.phase === "embeddings" ? `Эмбеддинги: ${status.vectors_processed} / ${status.vectors_total}` :
        status.phase === "calls" ? "Построение графа вызовов…" : `Индексация: ${status.processed ?? 0} / ${status.total ?? "…"}`,
      error: `Ошибка индексации: ${status.error ?? "подробности в журнале"}`,
    };
    byId("status").textContent = labels[status.state] ?? "Неизвестное состояние индекса";
    button.disabled = status.state === "indexing";
    if (button.disabled) statusTimer = setTimeout(refreshStatus, 750);
  } catch (error) {
    button.disabled = false;
    byId("status").textContent = error.message;
  }
}

byId("index-project").addEventListener("click", async () => {
  byId("index-project").disabled = true;
  try {
    await api("/api/index", {method: "POST"});
    await refreshStatus();
  } catch (error) {
    byId("status").textContent = error.message;
    byId("index-project").disabled = false;
  }
});

let searchRequest = 0;
byId("search-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const request = ++searchRequest;
  const q = byId("query").value.trim();
  if (!q) return;
  const status = byId("search-status");
  const results = byId("results");
  status.textContent = "Поиск…";
  results.replaceChildren();
  try {
    const mode = byId("search-mode").value;
    const data = await api(`/api/search?${new URLSearchParams({q, mode})}`);
    if (request !== searchRequest) return;
    status.textContent = data.results.length ? `Результатов: ${data.results.length}` : "Совпадений нет.";
    if (data.mode !== mode) status.textContent += " Использован полнотекстовый поиск.";
    for (const result of data.results) {
      const location = `${result.path}:${result.start_line}`;
      const label = result.name ? `${result.name} — ${location}` : location;
      const link = element("button", label, "result-link");
      link.type = "button";
      link.addEventListener("click", () => showSource(result.path, result.start_line, true, result.revision));
      const item = element("li");
      item.append(link, element("pre", result.snippet.split("\n").slice(0, 5).join("\n"), "preview"));
      results.append(item);
    }
  } catch (error) {
    if (request === searchRequest) status.textContent = error.message;
  }
});

refreshStatus();
