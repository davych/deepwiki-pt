const element = (id) => document.getElementById(id);
const view = element("view");
const phases = {
  scan: "冻结源码",
  graph: "构建代码图",
  planning: "规划 Wiki",
  writing: "编写 Wiki",
  publishing: "发布快照",
};
const skipReasons = { rule: "扫描规则", size: "超过大小限制", read_error: "读取错误", encoding: "文本编码" };
let panel;
let navPages;
let currentRoute = 0;
let noticeTimeout;
let stateRequest = 0;
let changingMcp = false;
let startingSync = false;

function node(tag, text = "", className = "") {
  const result = document.createElement(tag);
  if (text) result.textContent = text;
  if (className) result.className = className;
  return result;
}

function link(text, href, className = "") {
  const result = node("a", text, className);
  result.href = href;
  return result;
}

function urlFor(parameters, anchor = "") {
  const query = new URLSearchParams(parameters).toString();
  return "/" + (query ? "?" + query : "") + anchor;
}

function pageUrl(snapshotId, pageId) {
  return urlFor({ snapshot_id: snapshotId, page_id: pageId });
}

function sourceUrl(snapshotId, path, line) {
  return urlFor({ snapshot_id: snapshotId, path }, "#L" + line);
}

function route() {
  const query = new URLSearchParams(location.search);
  return {
    kind: query.has("path") ? "source" : query.has("page_id") ? "page" : query.get("view") || "wiki",
    snapshotId: query.get("snapshot_id"),
    pageId: query.get("page_id"),
    path: query.get("path"),
    query: query.get("query") || "",
    line: Number(location.hash.match(/^#L(\d+)$/)?.[1] || 1),
  };
}

async function request(path, method = "GET", data) {
  const headers = method === "GET" ? {} : { "X-DeepWiki-Request": "panel" };
  if (data !== undefined) headers["Content-Type"] = "application/json";
  const response = await fetch(path, { method, headers, body: JSON.stringify(data) });
  if (!response.ok) {
    const failure = await response.json().catch(() => ({}));
    throw new Error(failure.error || "请求失败，请重试。");
  }
  return response.json();
}

function get(path, parameters) {
  return request(path + "?" + new URLSearchParams(parameters));
}

function dateLabel(value) {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? String(value) : date.toLocaleString("zh-CN", { hour12: false });
}

function notify(text, isError = false) {
  clearTimeout(noticeTimeout);
  const notice = element("notice");
  notice.textContent = text;
  notice.classList.toggle("error", isError);
  notice.hidden = false;
  if (!isError) noticeTimeout = setTimeout(() => { notice.hidden = true; }, 6000);
}

function empty(message, description, actions = []) {
  const box = node("section", "", "empty-state");
  box.append(node("h2", message), node("p", description, "muted"));
  const row = node("div", "", "empty-actions");
  row.append(...actions);
  if (actions.length) box.append(row);
  return box;
}

function title(text, description = "", label = "") {
  const heading = node("div", "", "view-heading");
  if (label) heading.append(node("p", label, "eyebrow"));
  heading.append(node("h1", text));
  if (description) heading.append(node("p", description, "lede"));
  view.append(heading);
  return heading;
}

function paintSnapshot() {
  element("historical-snapshot")?.remove();
  const snapshotId = route().snapshotId;
  if (!snapshotId || !panel.publication || snapshotId === panel.publication.snapshot_id) return;
  const marker = node("p", "历史快照 " + snapshotId.slice(0, 8) + " · ", "snapshot-note");
  marker.id = "historical-snapshot";
  marker.append(link("打开最新 Wiki", "/"));
  view.prepend(marker);
}

function paintNavigation(active, snapshots, snapshotId) {
  const selected = ["wiki", "page"].includes(active.kind) ? "wiki" : active.kind === "source" ? "search" : active.kind;
  for (const nav of document.querySelectorAll("[data-view]")) {
    if (nav.dataset.view === selected) nav.setAttribute("aria-current", "page");
    else nav.removeAttribute("aria-current");
  }

  const key = JSON.stringify([active.pageId, snapshotId, snapshots]);
  if (key === navPages) return;
  navPages = key;
  element("wiki-navigation").hidden = !snapshots.length;
  const links = snapshots.map((page) => {
    const anchor = link(page.title, pageUrl(snapshotId, page.page_id), "wiki-link");
    if (page.page_id === active.pageId) anchor.setAttribute("aria-current", "page");
    return anchor;
  });
  element("wiki-links").replaceChildren(...links);
}

function paintControls() {
  const { project, publication, sync, mcp } = panel;
  document.title = project.name + " · DeepWiki";
  element("project-name").textContent = project.name;
  element("project-name").title = project.path;
  const indicator = element("publication-indicator");
  indicator.dataset.published = String(Boolean(publication));
  indicator.textContent = publication ? publication.file_count + " 个文件已发布" : "尚未发布";
  indicator.title = publication ? dateLabel(publication.published_at) : "";

  const running = sync.state === "running";
  element("sync").disabled = running || startingSync;
  element("sync-progress").hidden = !running;
  if (running) {
    const phase = phases[sync.stage] || "开始同步";
    const fraction = sync.total > 0 ? sync.completed + " / " + sync.total : "";
    if (element("sync-phase").textContent !== phase) element("sync-phase").textContent = phase;
    if (element("sync-count").textContent !== fraction) element("sync-count").textContent = fraction;
  } else {
    element("cancel-sync").disabled = false;
  }
  const toggle = element("mcp-toggle");
  toggle.disabled = changingMcp;
  if (!changingMcp) toggle.checked = mcp.enabled;
  element("mcp-state").textContent = mcp.enabled ? "已开启" : "已关闭";
  element("mcp-address").hidden = !mcp.enabled;
  element("mcp-url").textContent = mcp.url || "";
}

function renderIndex() {
  const { pages, publication } = panel;
  title("Wiki 目录", publication ? "已发布于 " + dateLabel(publication.published_at) : "");
  if (publication && pages.length) {
    const list = node("div", "", "page-list");
    for (const page of pages) {
      const item = node("article", "", "page-item");
      const heading = node("h2");
      heading.append(link(page.title, pageUrl(publication.snapshot_id, page.page_id)));
      item.append(heading, node("p", page.summary));
      list.append(item);
    }
    view.append(list);
    return;
  }
  if (publication) {
    view.append(empty("该快照没有 Wiki 页面", "可在同步记录里查看扫描结果。",
      [link("查看同步记录", urlFor({ view: "sync" }), "button")]));
    return;
  }
  view.append(empty("还没有 Wiki", "在本机设置中选择 Ollama 模型，然后同步项目以生成 Wiki 和源码索引。",
    [link("打开本机设置", urlFor({ view: "settings" }), "button")]));
}

async function renderPage(active, current) {
  const page = await get("/api/page", { snapshot_id: active.snapshotId, page_id: active.pageId });
  if (!current()) return;
  paintNavigation(active, page.navigation, page.snapshot_id);
  title(page.title, page.summary, "Wiki");
  const article = node("article", "", "article");
  for (const section of page.sections) {
    const block = node("section", "", "article-section");
    const markdown = node("div", "", "markdown");
    markdown.innerHTML = section.body_html;
    block.append(node("h2", section.heading), markdown);
    const references = node("ul", "", "evidence-list");
    for (const evidence of section.evidence) {
      const item = node("li");
      const range = evidence.start_line === evidence.end_line
        ? "L" + evidence.start_line : "L" + evidence.start_line + "–" + evidence.end_line;
      item.append(link(evidence.path + " · " + range, sourceUrl(page.snapshot_id, evidence.path, evidence.start_line)));
      references.append(item);
    }
    if (references.childElementCount) block.append(references);
    article.append(block);
  }
  if (page.related_page_ids.length) {
    const related = node("section", "", "related");
    const list = node("ul");
    for (const pageId of page.related_page_ids) {
      const peer = page.navigation.find((entry) => entry.page_id === pageId);
      const item = node("li");
      item.append(link(peer?.title || pageId, pageUrl(page.snapshot_id, pageId)));
      list.append(item);
    }
    related.append(node("h2", "关联页面"), list);
    article.append(related);
  }
  view.append(article);
}

async function renderSearch(active, current) {
  title("源码搜索", "按路径、符号或文字搜索已收录文件。");
  const snapshotId = active.snapshotId || panel.publication?.snapshot_id;
  if (!snapshotId) {
    view.append(empty("暂无源码索引", "完成首次 Sync 后即可搜索。"));
    return;
  }
  const form = node("form", "", "search-form");
  form.setAttribute("role", "search");
  const input = node("input");
  input.type = "search";
  input.value = active.query;
  input.maxLength = 300;
  input.required = true;
  input.placeholder = "例如 OrderCancelled";
  input.setAttribute("aria-label", "搜索路径、符号或文字");
  const submit = node("button", "搜索", "button primary");
  form.append(input, submit);
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (!input.value.trim()) return;
    const parameters = { view: "search", query: input.value.trim() };
    if (active.snapshotId) parameters.snapshot_id = active.snapshotId;
    navigate(urlFor(parameters));
  });
  view.append(form);
  if (!active.query) return;
  const matches = await get("/api/search", { snapshot_id: snapshotId, query: active.query });
  if (!current()) return;
  const results = node("div");
  results.append(node("p", matches.length ? "显示 " + matches.length + " 条匹配" : "没有匹配的文件、符号或文本。", "muted"));
  for (const match of matches) {
    const item = node("article", "", "result-item");
    const line = match.match_line ?? match.start_line;
    item.append(link(match.path + " · L" + line, sourceUrl(snapshotId, match.path, line)), node("pre", match.text));
    results.append(item);
  }
  view.append(results);
}

async function renderSource(active, current) {
  const source = await get("/api/source", { snapshot_id: active.snapshotId, path: active.path });
  if (!current()) return;
  const heading = title(source.path, "", "快照源码");
  heading.classList.add("source-heading");
  const lines = source.text.split("\n");
  const target = Math.min(Math.max(active.line, 1), lines.length);
  const pageSize = 250;
  const start = Math.floor((target - 1) / pageSize) * pageSize;
  const end = Math.min(start + pageSize, lines.length);
  const controls = node("div", "", "source-controls");
  if (start > 0) controls.append(link("上一段", sourceUrl(source.snapshot_id, source.path, start), "button small"));
  controls.append(node("span", `L${start + 1}–${end} / ${lines.length} 行`));
  if (end < lines.length) controls.append(link("下一段", sourceUrl(source.snapshot_id, source.path, end + 1), "button small"));
  const pre = node("pre", "", "source-box");
  pre.tabIndex = 0;
  pre.setAttribute("aria-label", "带行号的快照源码");
  for (let index = start; index < end; index++) {
    const lineNumber = index + 1;
    const line = node("span", "", lineNumber === target ? "source-line is-target" : "source-line");
    line.id = "L" + lineNumber;
    const anchor = link(String(lineNumber), "#L" + lineNumber, "line-number");
    anchor.setAttribute("aria-label", "第 " + lineNumber + " 行");
    line.append(anchor, node("span", lines[index] || "\u00a0"));
    pre.append(line);
  }
  view.append(controls, pre);
  const selected = element("L" + target);
  pre.scrollTop = selected.offsetTop - pre.offsetTop - pre.clientHeight / 3;
}

function renderSync() {
  const { sync, publication, project } = panel;
  title("同步记录");
  const facts = node("dl", "", "facts");
  function fact(label, value, isCode = false) {
    const detail = node("dd");
    detail.append(isCode ? node("code", value) : document.createTextNode(value));
    facts.append(node("dt", label), detail);
  }
  fact("项目目录", project.path, true);
  fact("当前快照", publication?.snapshot_id || "尚未发布", Boolean(publication));
  fact("发布时间", publication ? dateLabel(publication.published_at) : "—");
  if (publication) fact("已收录", publication.file_count + " 个文件 · " + publication.page_count + " 篇 Wiki");
  const labels = { idle: "尚未同步", running: "同步中", succeeded: "同步成功", failed: "同步失败", cancelled: "已取消" };
  fact("最近一次任务", labels[sync.state] || sync.state);
  if (sync.file_count !== null && sync.file_count !== undefined && sync.state !== "idle") {
    fact("本次扫描", sync.file_count + " 个文件");
  }
  if (sync.error) fact(phases[sync.stage] || "同步错误", sync.error);
  view.append(facts);
  const skips = sync.state === "idle" ? publication?.skipped : sync.skipped;
  if (!skips?.length) return;
  view.append(node("h2", "跳过项 · " + skips.length));
  const table = node("table", "", "skips");
  const head = node("thead");
  const header = node("tr");
  for (const label of ["路径", "原因"]) {
    const column = node("th", label);
    column.scope = "col";
    header.append(column);
  }
  head.append(header);
  const body = node("tbody");
  for (const skip of skips) {
    const row = node("tr");
    const path = node("td");
    path.append(node("code", skip.path));
    const reason = skipReasons[skip.reason] || skip.reason;
    row.append(path, node("td", skip.detail ? reason + " · " + skip.detail : reason));
    body.append(row);
  }
  table.append(head, body);
  view.append(table);
}

async function renderSettings(current) {
  title("本机设置", "这些设置供本机上的所有 DeepWiki 项目使用。");
  const settings = await request("/api/settings");
  if (!current()) return;
  view.append(element("settings-template").content.cloneNode(true));
  const form = element("settings-form");
  const codexPath = element("codex-path");
  const model = element("model");
  codexPath.value = settings.codex_path;
  model.value = settings.model;
  const status = element("provider-status");
  const save = form.querySelector("button");

  async function discover() {
    try {
      const discovery = await request("/api/provider");
      if (!current()) return;
      element("codex-discovery").textContent = discovery.cli
        ? discovery.cli.version + " · " + discovery.cli.codex_path : discovery.cli_error;
      const models = discovery.models || [];
      element("local-models").replaceChildren(...models.map((name) => new Option(name, name)));
      element("model-discovery").textContent = discovery.models_error
        || (models.length ? "已安装 " + models.length + " 个本地模型。" : "未发现已安装的本地模型。");
      if (models.length === 1 && !model.value) model.value = models[0];
    } catch (error) {
      if (!current()) return;
      element("codex-discovery").textContent = error.message;
      element("model-discovery").textContent = error.message;
    }
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    save.disabled = true;
    status.className = "";
    status.textContent = "正在检测本机推理…";
    try {
      await request("/api/settings", "PUT", { codex_path: codexPath.value.trim(), model: model.value.trim() });
      void discover();
      const result = await request("/api/provider/probe", "POST");
      status.textContent = result.available ? "本机推理可用" : "本机推理尚未就绪";
    } catch (error) {
      status.className = "error";
      status.textContent = error.message;
    } finally {
      save.disabled = false;
    }
  });
  void discover();
}

async function renderRoute() {
  if (!panel) return;
  const active = route();
  const callId = ++currentRoute;
  const current = () => currentRoute === callId;
  view.replaceChildren();
  view.setAttribute("aria-busy", "true");
  paintNavigation(active, panel.pages, panel.publication?.snapshot_id);
  try {
    if (active.kind === "page") await renderPage(active, current);
    else if (active.kind === "search") await renderSearch(active, current);
    else if (active.kind === "source") await renderSource(active, current);
    else if (active.kind === "sync") renderSync();
    else if (active.kind === "settings") await renderSettings(current);
    else renderIndex();
  } catch (error) {
    if (current()) view.replaceChildren(empty("无法打开", error.message, [link("返回 Wiki 目录", "/", "button")]));
  } finally {
    if (current()) {
      paintSnapshot();
      view.setAttribute("aria-busy", "false");
    }
  }
}

function navigate(path) {
  history.pushState({}, "", path);
  window.scrollTo(0, 0);
  element("main").focus({ preventScroll: true });
  void renderRoute();
}

async function refresh() {
  const requestId = ++stateRequest;
  const result = await request("/api/state");
  if (requestId !== stateRequest) return;
  const previous = panel;
  panel = result;
  paintControls();
  const active = route();
  const syncChanged = previous && JSON.stringify(previous.sync) !== JSON.stringify(panel.sync);
  const publicationChanged = previous?.publication?.snapshot_id !== panel.publication?.snapshot_id;
  if (!previous || (active.kind === "wiki" && (syncChanged || publicationChanged))
      || (active.kind === "sync" && syncChanged)
      || (active.kind === "search" && !active.snapshotId && publicationChanged)) {
    await renderRoute();
  } else if (publicationChanged) {
    paintSnapshot();
  }
  if (previous?.sync.state === "running" && panel.sync.state !== "running") {
    if (panel.sync.state === "succeeded") notify("已发布新快照。");
    else if (panel.sync.state === "failed") notify((phases[panel.sync.stage] || "同步") + "失败 · " + panel.sync.error, true);
    else if (panel.sync.state === "cancelled") notify("本次同步已取消。");
  }
}

async function startSync() {
  startingSync = true;
  element("sync").disabled = true;
  try {
    const sync = await request("/api/sync", "POST");
    ++stateRequest;
    panel.sync = sync;
    paintControls();
    if (route().kind === "sync") await renderRoute();
    await refresh();
  } catch (error) {
    notify(error.message, true);
  } finally {
    startingSync = false;
    if (panel) paintControls();
  }
}

element("sync").addEventListener("click", startSync);
element("cancel-sync").addEventListener("click", async (event) => {
  event.currentTarget.disabled = true;
  try {
    await request("/api/sync", "DELETE");
    await refresh();
  } catch (error) {
    notify(error.message, true);
    element("cancel-sync").disabled = false;
  }
});
element("mcp-toggle").addEventListener("change", async (event) => {
  const toggle = event.currentTarget;
  changingMcp = true;
  toggle.disabled = true;
  try {
    const updated = await request("/api/mcp", "PUT", { enabled: toggle.checked });
    ++stateRequest;
    panel.mcp = updated;
  } catch (error) {
    notify(error.message, true);
  } finally {
    changingMcp = false;
    paintControls();
  }
});
element("copy-mcp").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(panel.mcp.url);
    notify("MCP 地址已复制。");
  } catch {
    const range = document.createRange();
    range.selectNodeContents(element("mcp-url"));
    window.getSelection().removeAllRanges();
    window.getSelection().addRange(range);
    notify("已选中 MCP 地址。");
  }
});
document.addEventListener("click", (event) => {
  const anchor = event.target.closest("a[href]");
  if (!anchor || anchor.origin !== location.origin || event.button || event.metaKey
      || event.ctrlKey || event.shiftKey || event.altKey || anchor.getAttribute("href") === "#main") return;
  event.preventDefault();
  navigate(anchor.pathname + anchor.search + anchor.hash);
});
window.addEventListener("popstate", () => { void renderRoute(); });

async function poll() {
  try {
    await refresh();
  } catch (error) {
    if (!panel) notify(error.message, true);
  } finally {
    setTimeout(poll, panel?.sync.state === "running" ? 550 : 2200);
  }
}
void poll();
