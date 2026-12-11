const graphPanel = byId("graph-panel");
let graphSource;
let graphRequest = 0;

function selectGraphSource(path, line) {
  graphRequest++;
  graphSource = path.endsWith(".py") ? {path, line} : undefined;
  graphPanel.hidden = !graphSource;
  byId("graph-tree").replaceChildren();
  byId("graph-status").textContent = graphSource ? `Точка входа: ${path}:${line}` : "";
}

function sourceButton(path, line, text, selectGraph = false, revision) {
  const button = element("button", text ?? `${path}:${line}`, "source-link");
  button.type = "button";
  button.addEventListener("click", () => showSource(path, line, selectGraph, revision));
  return button;
}

async function graphBranch(container, params, direction, ancestors, request) {
  container.textContent = "Загрузка…";
  try {
    const graph = await api(`/api/calls?${new URLSearchParams({...params, direction})}`);
    if (request !== graphRequest) return;
    container.replaceChildren();
    if (!params.id) {
      const title = element("p", `${graph.node.name} — `);
      title.append(sourceButton(graph.node.path, graph.node.start_line));
      container.append(title);
    }
    if (!graph.edges.length) container.append(element("p", "Связи не найдены.", "muted"));
    const seen = new Set([...ancestors, graph.node.id]);
    const list = element("ul", undefined, "call-list");
    for (const edge of graph.edges) {
      const item = element("li");
      const location = sourceButton(edge.path, edge.line, `место вызова ${edge.path}:${edge.line}`);
      if (!edge.node) {
        item.append(element("span", `${edge.label} (цель не разрешена) — `), location);
      } else if (seen.has(edge.node.id)) {
        item.append(element("span", `${edge.node.name} (цикл) — `), location);
      } else {
        const details = element("details");
        details.append(element("summary", edge.node.name, "call-name"), location);
        const subtree = element("div");
        details.append(subtree);
        details.addEventListener("toggle", () => {
          if (details.open) graphBranch(subtree, {id: edge.node.id}, direction, seen, request);
        }, {once: true});
        item.append(details);
      }
      list.append(item);
    }
    container.append(list);
    if (graph.truncated) container.append(element("p", "Показаны первые 100 мест вызова.", "muted"));
  } catch (error) {
    if (request === graphRequest) container.textContent = error.message;
  }
}

byId("graph-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (!graphSource) return;
  graphBranch(byId("graph-tree"), graphSource, byId("graph-direction").value, [], ++graphRequest);
});
