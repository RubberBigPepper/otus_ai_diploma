function jsonRequest(method, data) {
  return {method, headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)};
}

const settingsForm = byId("model-form");
const modelStatus = byId("model-status");

async function loadSettings() {
  try {
    const settings = await api("/api/settings");
    for (const key of ["base_url", "model", "num_ctx"]) {
      settingsForm.elements.namedItem(key).value = settings[key];
    }
  } catch (error) {
    modelStatus.textContent = error.message;
  }
}

settingsForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const data = Object.fromEntries(new FormData(settingsForm));
  data.num_ctx = Number(data.num_ctx);
  try {
    await api("/api/settings", jsonRequest("PUT", data));
    modelStatus.textContent = "Настройки сохранены.";
  } catch (error) {
    modelStatus.textContent = error.message;
  }
});

function renderAnswer(container, answer, sources) {
  const citations = new Map(sources.map((source) => [source.citation.replace(/^\[|\]$/g, ""), source]));
  for (const part of answer.split(/(\[S\d+\])/g)) {
    const source = citations.get(part.slice(1, -1));
    if (source && part.startsWith("[")) {
      container.append(sourceButton(source.path, source.start_line, part, true, source.revision));
    } else {
      container.append(document.createTextNode(part));
    }
  }
}

let answerRequest = 0;
document.addEventListener("project-index-changed", () => {
  answerRequest++;
  for (const id of ["answer", "answer-sources", "ask-status"]) byId(id).replaceChildren();
  byId("ask-form").querySelector("button").disabled = false;
});

byId("ask-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const question = byId("question").value.trim();
  if (!question) return;
  const request = ++answerRequest;
  const status = byId("ask-status");
  const answer = byId("answer");
  const list = byId("answer-sources");
  const button = form.querySelector("button");
  button.disabled = true;
  status.textContent = "Ищем код и запрашиваем ответ у модели…";
  answer.replaceChildren();
  list.replaceChildren();
  try {
    const data = await api("/api/ask", jsonRequest("POST", {question}));
    if (request !== answerRequest) return;
    renderAnswer(answer, data.answer, data.sources);
    for (const source of data.sources) {
      const item = element("li");
      const range = `${source.path}:${source.start_line}–${source.end_line}`;
      item.append(sourceButton(source.path, source.start_line, `${source.citation} ${range}`, true, source.revision));
      list.append(item);
    }
    status.textContent = data.status === "unverified" ? "Модель не сослалась на найденные фрагменты." :
      data.truncated ? "Модель достигла лимита длины ответа." : "";
  } catch (error) {
    if (request === answerRequest) status.textContent = error.message;
  } finally {
    if (request === answerRequest) button.disabled = false;
  }
});

loadSettings();
