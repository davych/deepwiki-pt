const element = (id) => document.getElementById(id);
const view = element("view");
const phases = {
  scan: "冻结源码",
  embedding: "构建语义索引",
  graph: "构建代码图",
  planning: "规划 Wiki",
  writing: "撰写 Wiki 页面",
  publishing: "发布快照",
};
const skipReasons = { rule: "扫描规则", size: "超过大小限制", read_error: "读取错误", encoding: "文本编码" };
const modelPurposes = {
  planning: "模型根据项目结构和源码片段决定 Wiki 要写哪些主题，以及每篇页面要参考哪些文件。",
  writing: "模型根据选定的源码片段逐篇生成正文，解释实现和执行流程，并标出对应的源码引用。",
};
const providerNotes = {
  codex: "此步骤会把选中的源码片段发送给 Codex 云端模型。",
  ollama: "此步骤通过 Ollama 在本机处理选中的源码片段。",
};
const effortLabels = {
  none: "关闭", off: "关闭", on: "开启", minimal: "极低", low: "低", medium: "中", high: "高", xhigh: "很高", max: "最高",
};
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

function groupPages(pages) {
  const groups = new Map();
  for (const page of pages) {
    const id = page.group_id && page.group_title ? page.group_id : null;
    if (!groups.has(id)) groups.set(id, { id, title: id ? page.group_title : "其他页面", pages: [] });
    groups.get(id).pages.push(page);
  }
  return [...groups.values()];
}

function groupAnchor(id) {
  return "wiki-group-" + encodeURIComponent(id);
}

function groupUrl(group, snapshotId) {
  if (snapshotId === panel.publication?.snapshot_id) return urlFor({}, "#" + groupAnchor(group.id));
  return pageUrl(snapshotId, group.pages[0].page_id);
}

function route() {
  const query = new URLSearchParams(location.search);
  return {
    kind: query.has("path") ? "source" : query.has("page_id") ? "page" : query.get("view") || "wiki",
    snapshotId: query.get("snapshot_id"),
    pageId: query.get("page_id"),
    path: query.get("path"),
    query: query.get("query") || "",
    groupAnchor: location.hash.startsWith("#wiki-group-") ? location.hash.slice(1) : null,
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
  const navigation = element("wiki-navigation");
  const scrollPosition = navigation.scrollTop;
  navigation.hidden = !snapshots.length;
  const groups = groupPages(snapshots);
  const items = groups.flatMap((group) => {
    const links = group.pages.map((page) => {
      const anchor = link(page.title, pageUrl(snapshotId, page.page_id), "wiki-link");
      if (page.page_id === active.pageId) anchor.setAttribute("aria-current", "page");
      return anchor;
    });
    if (!group.id) return links;
    const heading = node("h2");
    heading.append(link(group.title, groupUrl(group, snapshotId), "wiki-group-link"));
    const section = node("section", "", "wiki-nav-group");
    section.append(heading, ...links);
    return [section];
  });
  element("wiki-links").replaceChildren(...items);
  navigation.scrollTop = scrollPosition;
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
  element("sync-label").textContent = sync.resumable ? "重新构建" : "Sync";
  element("sync").title = sync.resumable ? "重新捕获当前源码并从头生成；继续已有进度请点击“继续生成 Wiki”" : "捕获当前源码并生成 Wiki";
  element("index-only").disabled = running || startingSync;
  element("resume-sync").hidden = !sync.resumable;
  element("resume-sync").disabled = running || startingSync;
  element("sync-guidance").textContent = sync.resumable ? resumeGuidance(sync)
    : "可先构建索引，再生成 Wiki，方便调整 Ollama 上下文长度。";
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

function resumeGuidance(sync) {
  const saved = sync.indexed ? "源码和索引已保留" : "冻结源码和已完成进度已保留，语义索引尚未就绪";
  const pages = sync.saved_pages ? `，已保存 ${sync.saved_pages} 篇 Wiki` : "";
  let next = "点击“继续生成 Wiki”可从上次进度继续。";
  if (sync.error_category === "context_exceeded") {
    next = "请在本机 Ollama 调高 context length 后，点击“继续生成 Wiki”。";
  } else if (!sync.indexed) {
    next = "可检查本机 Ollama 嵌入模型，或点击“继续生成 Wiki”。";
  }
  return saved + pages + "。" + next;
}

function renderIndex() {
  const { pages, publication } = panel;
  title("Wiki 目录", publication ? "已发布于 " + dateLabel(publication.published_at) : "");
  if (publication && pages.length) {
    const groups = groupPages(pages);
    const grouped = groups.some((group) => group.id);
    if (grouped && groups.length > 1) {
      const navigation = node("nav", "", "wiki-group-directory");
      navigation.setAttribute("aria-label", "Wiki 分组");
      for (const group of groups) {
        if (group.id) navigation.append(link(group.title, groupUrl(group, publication.snapshot_id)));
      }
      view.append(navigation);
    }
    for (const group of groups) {
      const list = node("div", "", "page-list");
      for (const page of group.pages) {
        const item = node("article", "", "page-item");
        const heading = node(grouped ? "h3" : "h2");
        heading.append(link(page.title, pageUrl(publication.snapshot_id, page.page_id)));
        item.append(heading, node("p", page.summary));
        list.append(item);
      }
      if (!grouped) {
        view.append(list);
        continue;
      }
      const section = node("section", "", "wiki-index-group");
      const heading = node("h2", group.title, "wiki-group-heading");
      if (group.id) {
        heading.id = groupAnchor(group.id);
        heading.tabIndex = -1;
        section.setAttribute("aria-labelledby", heading.id);
      }
      section.append(heading, list);
      view.append(section);
    }
    return;
  }
  if (publication) {
    view.append(empty("该快照没有 Wiki 页面", "可在同步记录里查看扫描结果。",
      [link("查看同步记录", urlFor({ view: "sync" }), "button")]));
    return;
  }
  view.append(empty("还没有 Wiki", "在本机设置中为规划和撰写选择模型，然后同步项目以生成 Wiki 和源码索引。",
    [link("打开本机设置", urlFor({ view: "settings" }), "button")]));
}

function renderArticleFlow(page) {
  const flow = node("section", "", "article-flow");
  const steps = node("ol");
  for (const step of page.flow) {
    const item = node("li");
    item.append(link(step.label, sourceUrl(page.snapshot_id, step.path, step.start_line)));
    steps.append(item);
  }
  flow.append(node("h2", "执行流程"), steps);
  return flow;
}

function renderArticleSources(page) {
  const list = node("ul");
  const seen = new Set();
  for (const section of page.sections) {
    for (const evidence of section.evidence) {
      if (seen.has(evidence.path)) continue;
      seen.add(evidence.path);
      const item = node("li");
      item.append(link(evidence.path, sourceUrl(page.snapshot_id, evidence.path, evidence.start_line)));
      list.append(item);
    }
  }
  if (!seen.size) return null;
  const sources = node("details", "", "article-sources");
  sources.append(node("summary", "本页源码 · " + seen.size), list);
  return sources;
}

async function renderPage(active, current) {
  const page = await get("/api/page", { snapshot_id: active.snapshotId, page_id: active.pageId });
  if (!current()) return;
  paintNavigation(active, page.navigation, page.snapshot_id);
  const group = groupPages(page.navigation).find((entry) => entry.id && entry.id === page.group_id);
  if (group) {
    const trail = node("nav", "", "wiki-location");
    trail.setAttribute("aria-label", "页面位置");
    const separator = node("span", "/");
    separator.setAttribute("aria-hidden", "true");
    trail.append(link("Wiki 目录", "/"), separator, link(group.title, groupUrl(group, page.snapshot_id)));
    view.append(trail);
  }
  title(page.title, page.summary, group ? "" : "Wiki");
  const article = node("article", "", "article");
  if (group) {
    const sources = renderArticleSources(page);
    if (sources) article.append(sources);
  }
  if (page.flow?.length) article.append(renderArticleFlow(page));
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
  if (project.config_path) fact("项目配置", project.config_path, true);
  if (project.database_path) fact("SQLite 数据库", project.database_path, true);
  fact("当前快照", publication?.snapshot_id || "尚未发布", Boolean(publication));
  fact("发布时间", publication ? dateLabel(publication.published_at) : "—");
  if (publication) fact("已收录", publication.file_count + " 个文件 · " + publication.page_count + " 篇 Wiki");
  const labels = { idle: "尚未同步", running: "同步中", succeeded: "同步成功", paused: "已暂停，等待继续", failed: "同步失败", cancelled: sync.resumable ? "已暂停，进度已保存" : "已取消" };
  fact("最近一次任务", labels[sync.state] || sync.state);
  if (sync.file_count !== null && sync.file_count !== undefined && sync.state !== "idle") {
    fact("本次扫描", sync.file_count + " 个文件");
  }
  if (sync.error) fact(phases[sync.stage] || "同步错误", sync.error);
  if (sync.resumable) fact("续跑进度", resumeGuidance(sync));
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

function setSettingsFeedback(status, message, state = "") {
  status.textContent = message;
  status.dataset.state = state;
}

function mountModelSettings(task, profile, loadModels, current) {
  const section = element("model-settings-template").content.firstElementChild.cloneNode(true);
  const heading = section.querySelector("h2");
  heading.id = task + "-settings";
  heading.textContent = phases[task];
  section.setAttribute("aria-labelledby", heading.id);
  section.querySelector(".model-purpose").textContent = modelPurposes[task];

  function field(name) {
    const select = section.querySelector(`[data-field="${name}"]`);
    select.id = task + "-" + name;
    select.parentElement.querySelector("label").htmlFor = select.id;
    return select;
  }

  const provider = field("provider");
  const model = field("model");
  const effort = field("effort");
  const providerNote = section.querySelector("[data-provider-note]");
  const modelNote = section.querySelector("[data-model-note]");
  const retry = section.querySelector(".model-retry");
  const feedback = section.querySelector(".settings-feedback");
  providerNote.id = task + "-provider-note";
  modelNote.id = task + "-model-note";
  provider.setAttribute("aria-describedby", providerNote.id);
  model.setAttribute("aria-describedby", modelNote.id);
  provider.value = profile.provider;
  let models = [];
  let modelRequest = 0;

  function setEfforts(preferred = "default") {
    const selected = models.find((entry) => entry.name === model.value);
    const efforts = new Set(["default", ...(selected?.efforts || [])]);
    if (!selected && preferred) efforts.add(preferred);
    const defaultLabel = effortLabels[selected?.default_effort];
    effort.replaceChildren(...Array.from(efforts, (value) => {
      if (value === "default") return new Option(defaultLabel ? `默认（${defaultLabel}）` : "默认", value);
      return new Option(effortLabels[value] || value, value);
    }));
    effort.value = efforts.has(preferred) ? preferred : "default";
    effort.parentElement.hidden = !model.value;
    effort.disabled = efforts.size === 1;
  }

  function setModels(selected, placeholder, preferredEffort) {
    const options = models.map(({ name }) => new Option(name, name));
    if (selected && !models.some(({ name }) => name === selected)) {
      options.unshift(new Option(selected + "（已保存）", selected));
    }
    model.replaceChildren(new Option(placeholder, ""), ...options);
    model.value = selected;
    model.disabled = !options.length;
    setEfforts(preferredEffort);
  }

  async function discoverModels(selected = model.value, preferredEffort = effort.value, refresh = false) {
    const providerName = provider.value;
    const requestId = ++modelRequest;
    models = [];
    model.parentElement.hidden = !providerName;
    modelNote.parentElement.hidden = !providerName;
    providerNote.hidden = !providerName;
    providerNote.textContent = providerNotes[providerName] || "";
    retry.hidden = true;
    setModels(selected, "正在读取模型…", preferredEffort);
    if (!providerName) return;
    model.disabled = effort.disabled = true;

    modelNote.textContent = "正在读取模型列表…";
    const discovery = await loadModels(providerName, refresh);
    if (!current() || requestId !== modelRequest) return;
    models = discovery.models || [];
    const emptyMessage = providerName === "ollama" ? "未发现已安装的本地模型。" : "未发现可用的 Codex 模型。";
    modelNote.textContent = discovery.models_error || (models.length ? "" : emptyMessage);
    retry.hidden = !modelNote.textContent;
    modelNote.parentElement.hidden = !modelNote.textContent;
    setModels(selected, models.length ? "选择模型" : "暂无可用模型", preferredEffort);
  }

  provider.addEventListener("change", () => { void discoverModels("", "default"); });
  model.addEventListener("change", () => { setEfforts(); });
  retry.addEventListener("click", () => { void discoverModels(model.value, effort.value, true); });
  element("model-settings").append(section);
  void discoverModels(profile.model, profile.effort);
  return {
    task,
    feedback,
    read: () => ({ provider: provider.value, model: model.value, effort: effort.value || "default" }),
    discoverModels,
  };
}

async function renderSettings(current) {
  title("本机设置", "为 Wiki 生成的各个步骤选择模型。设置适用于本机上的所有 DeepWiki 项目。");
  const settings = await request("/api/settings");
  if (!current()) return;
  view.append(element("settings-template").content.cloneNode(true));
  const form = element("settings-form");
  const fields = element("settings-fields");
  const cliFields = element("codex-settings");
  const codexPath = element("codex-path");
  const cliNote = element("codex-discovery");
  const status = element("settings-status");
  const save = element("save-settings");
  const modelCatalogs = new Map();
  let savedPath = settings.codex_path || "";
  let cliRequest = 0;
  codexPath.value = savedPath;

  function loadModels(provider, refresh) {
    if (refresh || !modelCatalogs.has(provider)) {
      const catalog = get("/api/provider", { provider }).catch((error) => ({ models_error: error.message }));
      modelCatalogs.set(provider, catalog);
    }
    return modelCatalogs.get(provider);
  }

  const tasks = Object.keys(modelPurposes).map((task) => mountModelSettings(task, settings[task], loadModels, current));

  async function discoverCli() {
    const requestId = ++cliRequest;
    const needsCli = tasks.some(({ read }) => read().provider === "codex");
    cliFields.hidden = !needsCli;
    if (!needsCli) {
      cliNote.textContent = "";
      return;
    }
    cliNote.textContent = "正在查找 Codex CLI…";
    try {
      const discovery = await request("/api/provider");
      if (current() && requestId === cliRequest) cliNote.textContent = discovery.cli
        ? discovery.cli.version + " · " + discovery.cli.codex_path : discovery.cli_error;
    } catch (error) {
      if (current() && requestId === cliRequest) cliNote.textContent = error.message;
    }
  }

  form.addEventListener("change", (event) => {
    if (event.target.matches('[data-field="provider"]')) void discoverCli();
  });

  form.addEventListener("input", () => {
    setSettingsFeedback(status, "");
    for (const { feedback } of tasks) setSettingsFeedback(feedback, "");
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (save.disabled) return;
    const path = codexPath.value.trim();
    const profiles = Object.fromEntries(tasks.map(({ task, read }) => [task, read()]));
    save.disabled = fields.disabled = true;
    setSettingsFeedback(status, "正在保存设置…");
    try {
      await request("/api/settings", "PUT", { codex_path: path, ...profiles });
      if (!current()) return;
      setSettingsFeedback(status, "设置已保存。", "ready");
      if (path !== savedPath) {
        savedPath = path;
        modelCatalogs.clear();
        void discoverCli();
        for (const step of tasks) void step.discoverModels();
      }
      for (const { task, feedback } of tasks) {
        const profile = profiles[task];
        let message = profile.provider ? "请选择模型。" : "请选择模型提供方。";
        if (profile.model) message = "等待检测…";
        setSettingsFeedback(feedback, message);
      }
      for (const { task, feedback } of tasks) {
        if (!current() || !profiles[task].model) continue;
        setSettingsFeedback(feedback, "正在检测推理…");
        try {
          const result = await request("/api/provider/probe", "POST", { task });
          setSettingsFeedback(feedback, result.available ? "推理可用。" : "推理尚未就绪。", result.available ? "ready" : "error");
        } catch (error) {
          setSettingsFeedback(feedback, error.message, "error");
        }
      }
    } catch (error) {
      setSettingsFeedback(status, error.message, "error");
    } finally {
      save.disabled = fields.disabled = false;
    }
  });
  void discoverCli();
}

async function renderRoute(followAnchor = false) {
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
      const target = followAnchor && active.kind === "wiki" && active.groupAnchor ? element(active.groupAnchor) : null;
      if (target) {
        target.scrollIntoView({ block: "start" });
        target.focus({ preventScroll: true });
      }
    }
  }
}

function navigate(path) {
  history.pushState({}, "", path);
  window.scrollTo(0, 0);
  element("main").focus({ preventScroll: true });
  void renderRoute(true);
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
    await renderRoute(!previous);
  } else if (publicationChanged) {
    paintSnapshot();
  }
  if (previous?.sync.state === "running" && panel.sync.state !== "running") {
    if (panel.sync.state === "succeeded") notify("已发布新快照。");
    else if (panel.sync.state === "paused") notify(resumeGuidance(panel.sync));
    else if (panel.sync.state === "failed") notify((phases[panel.sync.stage] || "同步") + "失败 · " + panel.sync.error, true);
    else if (panel.sync.state === "cancelled") notify(panel.sync.resumable ? resumeGuidance(panel.sync) : "本次同步已取消。");
  }
}

async function runSync(path) {
  if (startingSync || panel?.sync.state === "running") return;
  startingSync = true;
  paintControls();
  try {
    const sync = await request(path, "POST");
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

element("sync").addEventListener("click", () => runSync("/api/sync"));
element("index-only").addEventListener("click", () => runSync("/api/sync?stage=index"));
element("resume-sync").addEventListener("click", () => runSync("/api/sync/resume"));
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
window.addEventListener("popstate", () => { void renderRoute(true); });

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
