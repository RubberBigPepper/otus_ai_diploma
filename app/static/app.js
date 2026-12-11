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
let projectStatus;
let submittingProject = false;
let pickingProject = false;
const projectPath = byId("project-path");

function updateProjectControls() {
  const busy = !projectStatus || submittingProject || projectStatus.state === "indexing";
  const path = projectPath.value.trim();
  const changed = Boolean(path && projectStatus && path !== projectStatus.indexed_path);
  projectPath.disabled = busy;
  byId("pick-project").disabled = busy || pickingProject;
  const button = byId("index-project");
  button.disabled = busy || pickingProject || !path;
  button.classList.toggle("path-changed", changed && !busy);
  byId("project-hint").hidden = !changed || busy;
}

function resetProjectResults() {
  searchRequest++;
  sourceRequest++;
  for (const id of ["results", "search-status", "source-code", "source-pages"]) byId(id).replaceChildren();
  byId("source-path").textContent = "Выберите результат поиска.";
  selectGraphSource("", 1);
  document.dispatchEvent(new Event("project-index-changed"));
}

async function refreshStatus() {
  clearTimeout(statusTimer);
  try {
    const status = await api("/api/status");
    if (!projectStatus || projectStatus.state === "indexing") projectPath.value = status.project_path;
    if (projectStatus && status.indexed_path !== projectStatus.indexed_path) resetProjectResults();
    projectStatus = status;
    const labels = {
      idle: "Проект не проиндексирован",
      ready: `Индекс готов: ${status.processed ?? status.total ?? 0} файлов · ${status.semantic ? "гибридный поиск" : "полнотекстовый поиск"}`,
      indexing: status.phase === "embeddings" ? `Эмбеддинги: ${status.vectors_processed} / ${status.vectors_total}` :
        status.phase === "calls" ? "Построение графа вызовов…" : `Индексация: ${status.processed ?? 0} / ${status.total ?? "…"}`,
      error: `Ошибка индексации: ${status.error ?? "подробности в журнале"}`,
    };
    byId("status").textContent = labels[status.state] ?? "Неизвестное состояние индекса";
    if (status.state === "indexing") statusTimer = setTimeout(refreshStatus, 750);
  } catch (error) {
    byId("status").textContent = error.message;
    if (!projectStatus || projectStatus.state === "indexing") statusTimer = setTimeout(refreshStatus, 2000);
  }
  updateProjectControls();
}

projectPath.addEventListener("input", updateProjectControls);

byId("project-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (byId("index-project").disabled) return;
  submittingProject = true;
  updateProjectControls();
  try {
    const status = await api("/api/index", jsonRequest("POST", {path: projectPath.value.trim()}));
    projectPath.value = status.project_path;
    await refreshStatus();
  } catch (error) {
    byId("status").textContent = error.message;
  } finally {
    submittingProject = false;
    updateProjectControls();
  }
});

const folderDialog = byId("project-dialog");
let currentFolder;
let folderRequest = 0;

async function showFolders(path) {
  const request = ++folderRequest;
  const list = byId("folder-list");
  const label = byId("folder-location");
  const choose = byId("choose-current-folder");
  choose.disabled = true;
  list.replaceChildren();
  label.textContent = "Загрузка…";
  try {
    const params = new URLSearchParams(path ? {path} : {});
    const folder = await api(`/api/project/folders?${params}`);
    if (request !== folderRequest || !folderDialog.open) return;
    currentFolder = folder.path;
    label.textContent = folder.path;
    const entries = folder.parent ? [{name: "↑ На уровень выше", path: folder.parent}, ...folder.children] : folder.children;
    for (const entry of entries) {
      const item = element("li");
      const button = element("button", entry.name, "source-link");
      button.addEventListener("click", () => showFolders(entry.path));
      item.append(button);
      list.append(item);
    }
    choose.disabled = false;
  } catch (error) {
    if (request !== folderRequest || !folderDialog.open) return;
    if (path) await showFolders();
    else label.textContent = error.message;
  }
}

folderDialog.addEventListener("close", () => {
  folderRequest++;
  if (folderDialog.returnValue === "choose") projectPath.value = currentFolder;
  updateProjectControls();
});

byId("pick-project").addEventListener("click", async () => {
  if (projectStatus.mounted_project) {
    folderDialog.returnValue = "";
    folderDialog.showModal();
    await showFolders(projectPath.value.trim());
    return;
  }
  pickingProject = true;
  updateProjectControls();
  try {
    const selection = await api("/api/project/pick", jsonRequest("POST", {path: projectPath.value.trim() || "."}));
    if (selection.path) projectPath.value = selection.path;
  } catch (error) {
    byId("status").textContent = error.message;
  } finally {
    pickingProject = false;
    updateProjectControls();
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
