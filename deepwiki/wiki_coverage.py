"""Discover Wiki topics from the frozen repository before requesting prose."""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import PurePosixPath
import re
from typing import TYPE_CHECKING

from .graph import SourceGraph
from .workspaces import find_workspaces

if TYPE_CHECKING:
    from .wiki import WikiConfig


MIN_RUNTIME_FILES = 24
MAX_TOPIC_SEEDS = 6
FEATURE_CONTAINERS = {"domains", "features", "pages", "routes", "screens", "views"}
WORKSPACE_CONTAINERS = {"apps", "libs", "packages", "services"}
TEST_DIRECTORIES = {"__tests__", "spec", "specs", "test", "tests", "e2e"}
ENTRY_STEMS = {"app", "bootstrap", "cli", "index", "main", "server"}
ROUTE_STEMS = {"route", "routes", "router", "routing"}
ROUTE_REGISTRATION = re.compile(r"<(?:Route|Routes)\b|\bcreate(?:Browser|Hash|Memory)Router\s*\(")
COMMON_LIBRARY_PREFIXES = {"base", "common", "core", "index", "shared", "test", "types", "util", "utils"}
WORD_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
NON_ID = re.compile(r"[^a-z0-9]+")
TEST_STEM = re.compile(r"^test_|[._-](?:spec|test)$", re.IGNORECASE)


@dataclass(frozen=True)
class Topic:
    page_id: str
    group_id: str
    group_title: str
    title: str
    question: str
    kind: str
    scope_paths: tuple[str, ...]
    seed_paths: tuple[str, ...]
    owned_paths: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Module:
    path: str
    label: str
    kind: str
    files: tuple[str, ...]
    entries: tuple[str, ...]


def _within(path: str, scope: str) -> bool:
    return scope == "." or path == scope or path.startswith(scope + "/")


def _words(text: str) -> list[str]:
    separated = WORD_BOUNDARY.sub(" ", text)
    return re.findall(r"[^\W_]+", separated, flags=re.UNICODE)


def _label(text: str) -> str:
    acronyms = {"api", "ci", "css", "html", "http", "sdk", "ui"}
    return " ".join(word.upper() if word.lower() in acronyms else word[:1].upper() + word[1:] for word in _words(text))


def _identifier(namespace: str, key: str) -> str:
    name = NON_ID.sub("-", WORD_BOUNDARY.sub("-", key).lower()).strip("-") or "topic"
    digest = sha256(f"{namespace}\0{key}".encode()).hexdigest()[:10]
    return f"{namespace}-{name}"[:37].rstrip("-") + "-" + digest


def _topic(
    page_id: str, group_id: str, group_title: str, title: str, question: str, kind: str,
    scope: Iterable[str], seeds: Iterable[str], *, owned: Iterable[str] = (),
) -> Topic:
    scope_paths = tuple(sorted(set(scope)))
    allowed = set(scope_paths)
    seed_paths = tuple(dict.fromkeys(path for path in seeds if path in allowed))[:MAX_TOPIC_SEEDS]
    owned_paths = tuple(sorted(allowed.intersection(owned)))
    return Topic(page_id, group_id, group_title, title, question, kind, scope_paths, seed_paths, owned_paths)


def _fallback_module(path: str) -> str:
    folders = PurePosixPath(path).parts[:-1]
    if not folders:
        return "."
    depth = 2 if folders[0] in WORKSPACE_CONTAINERS else 1
    return "/".join(folders[:depth])


def _discover_modules(files: Mapping[str, str], runtime: tuple[str, ...]) -> list[_Module]:
    workspaces = find_workspaces(files)
    paths_by_module = defaultdict(list)
    for path in runtime:
        parents = PurePosixPath(path).parents
        workspace = next((parent.as_posix() for parent in parents if parent.as_posix() in workspaces), None)
        paths_by_module[workspace or _fallback_module(path)].append(path)

    modules = []
    remaining = []
    for path, sources in paths_by_module.items():
        workspace = workspaces.get(path)
        if workspace:
            entries = tuple(entry for entry in workspace.entry_points if entry in sources)
            modules.append(_Module(path, workspace.name, workspace.kind, tuple(sources), entries))
        elif len(sources) >= 3 and (path != "." or not workspaces):
            entries = tuple(source for source in sources if PurePosixPath(source).stem.lower() in ENTRY_STEMS)
            label = _label(PurePosixPath(path).name) or "根模块"
            modules.append(_Module(path, label, "module", tuple(sources), entries))
        elif path != "." or not workspaces:
            remaining.extend(sources)
    if remaining and not workspaces:
        root = next((module for module in modules if module.path == "."), None)
        if root:
            modules.remove(root)
            remaining.extend(root.files)
        entries = tuple(path for path in sorted(remaining) if PurePosixPath(path).stem.lower() in ENTRY_STEMS)
        modules.append(_Module(".", "根模块", "module", tuple(sorted(remaining)), entries))
    kind_order = {"application": 0, "library": 1, "package": 2, "module": 3}
    return sorted(modules, key=lambda module: (kind_order[module.kind], module.path))


def _is_test(path: str) -> bool:
    parts = PurePosixPath(path.lower()).parts
    if any(part.startswith(".") for part in parts[:-1]):
        return False
    return bool(set(parts[:-1]) & TEST_DIRECTORIES or TEST_STEM.search(PurePosixPath(parts[-1]).stem))


def _is_route(path: str, source: str) -> bool:
    file = PurePosixPath(path)
    return bool(
        ROUTE_STEMS.intersection(word.lower() for word in _words(file.stem))
        or ROUTE_STEMS.intersection(part.lower() for part in file.parts[:-1])
        or ROUTE_REGISTRATION.search(source)
    )


def _routed_files(module: _Module, files: Mapping[str, str], outgoing: Mapping[str, list[str]]) -> set[str]:
    owned = set(module.files)
    registrations = {path for path in owned if ROUTE_REGISTRATION.search(files[path])}
    if not registrations:
        return set()
    pending = list(module.entries or registrations)
    reachable = set()
    while pending:
        path = pending.pop()
        if path not in reachable:
            reachable.add(path)
            pending.extend(target for target in outgoing.get(path, ()) if target in owned)
    return reachable if reachable & registrations else set()


def _test_paths(
    core: set[str], files: Mapping[str, str], incoming: Mapping[str, list[str]], scope: str = "",
) -> list[str]:
    linked = {source for path in core for source in incoming.get(path, ()) if _is_test(source)}
    stems = {PurePosixPath(path).stem.casefold() for path in core}
    local = {
        path for path in files if _is_test(path) and (
            (scope and _within(path, scope))
            or TEST_STEM.sub("", PurePosixPath(path).stem).casefold() in stems
        )
    }
    return sorted(linked) + sorted(local - linked)


def _feature_directories(
    module: _Module, routes: set[str], files: Mapping[str, str], routed: set[str],
) -> dict[str, set[str]]:
    features = defaultdict(set)
    standalone = []
    for path in module.files:
        relative = PurePosixPath(path).relative_to(module.path)
        root = PurePosixPath(module.path).name
        parts = (root, *relative.parts) if root.lower() in FEATURE_CONTAINERS else relative.parts
        container = next((index for index, part in enumerate(parts[:-1]) if part.lower() in FEATURE_CONTAINERS), None)
        if container is None:
            continue
        child = parts[container + 1]
        if container < len(parts) - 2:
            key = "-".join(_words(child)).casefold()
            if key:
                features[key].add(path)
        elif path not in module.entries:
            standalone.append((path, parts[container].lower()))

    for path, container in standalone:
        stem = PurePosixPath(path).stem
        words = _words(stem)
        key = "-".join(words).casefold()
        if not key or key in ENTRY_STEMS | ROUTE_STEMS:
            continue
        if routed and container == "features" and PurePosixPath(path).suffix in {".js", ".ts", ".mjs", ".mts"}:
            keywords = {word.casefold() for word in words}
            candidates = {
                name: max(len(keywords.intersection(word.casefold() for word in _words(PurePosixPath(candidate).stem)))
                          for candidate in paths)
                for name, paths in features.items()
            }
            # A helper with a matching feature's implementation belongs with that feature.
            best = max(candidates, key=candidates.get, default=None)
            if best and candidates[best]:
                features[best].add(path)
        elif path in routes or files[path].count("\n") >= 20:
            # A route file next to its implementation directory commonly shares the same feature name.
            top = words[0].casefold()
            features[top if top in features else key].add(path)
    active = {key: paths & routed for key, paths in features.items() if paths & routed}
    return active or dict(features)


def _library_features(module: _Module, files: Mapping[str, str]) -> dict[str, set[str]]:
    by_area = defaultdict(set)
    for path in module.files:
        parts = PurePosixPath(path).relative_to(module.path).parts
        parts = parts[1:] if parts[0] in {"src", "lib"} else parts
        if len(parts) > 1:
            key = "-".join(_words(parts[0])).casefold()
        else:
            words = _words(PurePosixPath(parts[0]).stem)
            if len(words) >= 3 and words[0].casefold() == "use":
                words = words[1:]
            if len(words) < 2:
                continue
            key = words[0].casefold()
        if key and key not in COMMON_LIBRARY_PREFIXES:
            by_area[key].add(path)
    features = {
        key: paths for key, paths in by_area.items()
        if len(paths) >= 3 and sum(files[path].count("\n") for path in paths) >= 60
    }
    transport_terms = {"client", "fetch", "http", "transport"}
    support_terms = {"auth", "authorization", "error", "errors", "role", "roles", "session"}
    words = {path: {word.casefold() for word in _words(PurePosixPath(path).stem)} for path in module.files}
    transport = {path for path, labels in words.items() if labels & transport_terms}
    transport_support = {path for path, labels in words.items() if labels & support_terms}
    if transport and transport_support:
        features["request-transport-auth-and-errors"] = transport | transport_support

    style_files = {
        path for path in files if _within(path, module.path)
        and (
            PurePosixPath(path).suffix in {".css", ".scss", ".sass", ".less"}
            or {"theme", "tailwind"}.intersection(word.casefold() for word in _words(PurePosixPath(path).stem))
        )
    }
    if style_files and any(PurePosixPath(path).suffix in {".jsx", ".tsx", ".vue", ".svelte"} for path in module.files):
        components = features.pop("shadcn", set()) | features.pop("theme", set())
        features["ui-components-and-theme"] = components | style_files | set(module.entries)
    return features


def _rank_files(
    paths: Iterable[str], graph: SourceGraph, incoming: Mapping[str, list[str]], routes: set[str],
) -> list[str]:
    return sorted(paths, key=lambda path: (
        path not in routes,
        PurePosixPath(path).stem.casefold() in {"index", "types"},
        not bool(graph.symbols.get(path)),
        -len(incoming.get(path, ())),
        -min(20, len(graph.symbols.get(path, ()))),
        path.count("/"),
        path,
    ))


def _feature_topic(
    module: _Module, key: str, core: set[str], files: Mapping[str, str], runtime: set[str],
    graph: SourceGraph, incoming: Mapping[str, list[str]], outgoing: Mapping[str, list[str]], routes: set[str],
) -> Topic:
    owned = _rank_files(core & runtime, graph, incoming, routes)
    supporting = sorted(core - runtime)
    # Include the actual router and immediate operational dependencies while leaving local implementation first.
    routers = sorted({
        source for path in core for source in incoming.get(path, ())
        if source not in core and _within(source, module.path) and source in runtime and _is_route(source, files[source])
    })
    dependencies = Counter(
        target for path in core for target in outgoing.get(path, ()) if target in runtime and target not in core
    )
    connected = sorted(dependencies, key=lambda path: (-dependencies[path], not _within(path, module.path), path))
    tests = _test_paths(core, files, incoming)
    title = _label(key)
    question = f"{module.label} 的{title}从哪里进入，主要流程、状态、依赖、边界情况和验证方式是什么？"
    return _topic(
        _identifier("feature", f"{module.path}/{key}"), _identifier("module", module.path), module.label,
        title, question, "feature", [*core, *routers, *connected, *tests],
        [*owned[:3], *supporting[:1], *routers[:1], *connected[:1], *tests[:1], *owned[3:], *supporting[1:]],
        owned=owned,
    )


def _module_topics(
    module: _Module, files: Mapping[str, str], runtime: set[str], graph: SourceGraph,
    incoming: Mapping[str, list[str]], outgoing: Mapping[str, list[str]], route_targets: set[str],
) -> list[Topic]:
    core = set(module.files)
    rank = _rank_files(core, graph, incoming, route_targets)
    features = _feature_directories(module, route_targets, files, _routed_files(module, files, outgoing))
    if module.kind == "library":
        for label, paths in _library_features(module, files).items():
            features.setdefault(label, set()).update(paths)
    children = [
        _feature_topic(module, label, paths, files, runtime, graph, incoming, outgoing, route_targets)
        for label, paths in sorted(features.items())
    ]
    manifest = f"{module.path}/package.json"
    manifest_paths = [manifest] if manifest in files else []
    tests = _test_paths(core, files, incoming, module.path)
    entries = list(dict.fromkeys([*(path for path in rank if _is_route(path, files[path])), *module.entries]))
    # Use one representative per feature before choosing a second file from any one area.
    representatives = [child.seed_paths[0] for child in children if child.seed_paths]
    overview = _topic(
        _identifier("overview", module.path), _identifier("module", module.path), module.label,
        f"{module.label} 概览", f"{module.label} 承担哪些职责，入口、功能边界和关键依赖在哪里？",
        "module", [*core, *manifest_paths, *tests],
        [*entries[:2], *manifest_paths, *representatives[:3], *rank],
    )
    return [overview, *children]


def _configured_topics(
    values: Mapping[str, tuple[str, ...]], files: Mapping[str, str], runtime: set[str], graph: SourceGraph,
    incoming: Mapping[str, list[str]], route_targets: set[str], *, as_flow: bool,
) -> list[Topic]:
    topics = []
    kind = "feature" if as_flow else "module"
    namespace = "custom-flow" if as_flow else "custom-module"
    for name, prefixes in values.items():
        scope = [path for path in files if any(_within(path, prefix) for prefix in prefixes)]
        if not scope:
            continue
        rank = _rank_files((path for path in scope if path in runtime), graph, incoming, route_targets)
        ranked_scope = rank + sorted(set(scope) - set(rank))
        representatives = [next((path for path in ranked_scope if _within(path, prefix)), None) for prefix in prefixes]
        question = f"{name}的实际入口、执行流程、依赖、异常情况和验证方式是什么？"
        topics.append(_topic(
            _identifier(namespace, name), "configured-topics", "项目指定主题", name, question, kind,
            scope, [*(path for path in representatives if path is not None), *ranked_scope],
            owned=(path for path in scope if not _is_test(path)) if as_flow else (),
        ))
    return topics


def _guide_topics(files: Mapping[str, str]) -> list[Topic]:
    development = []
    tests = []
    for path in sorted(files):
        file = PurePosixPath(path.lower())
        name = file.name
        if not file.parent.parts and name in {"package.json", "pyproject.toml", "readme.md", "makefile", "taskfile.yml"}:
            development.append(path)
        elif name == ".gitlab-ci.yml" or path.startswith(".github/workflows/") or name.startswith(("dockerfile", "docker-compose", "compose.")):
            development.insert(0, path)
        elif re.search(r"(?:vite|webpack|rollup|next|tsconfig)(?:[.-]|$)", name):
            development.append(path)
        if _is_test(path) or re.search(r"(?:playwright|pytest|vitest|jest)(?:[.-]|$)|test[_-]plan", name):
            tests.append(path)

    topics = []
    if development:
        topics.append(_topic(
            "development-and-delivery", "development", "开发与交付", "开发、构建与交付",
            "如何运行和构建项目，环境配置及交付流程在哪里定义？", "guide", development, development,
        ))
    if tests:
        support = [path for path in development if PurePosixPath(path).name in {"package.json", "pyproject.toml"}]
        config = [path for path in tests if re.search(r"(?:config|test[_-]plan)", PurePosixPath(path).name, re.I)]
        # Representative tests from different directory roots help distinguish unit and end-to-end checks.
        roots = {}
        for path in tests:
            root = _fallback_module(path)
            roots.setdefault(root, path)
        topics.append(_topic(
            "testing-and-validation", "development", "开发与交付", "测试与验证",
            "项目怎样验证关键路径，测试入口、执行命令、测试层次和已覆盖的场景有哪些？",
            "guide", [*tests, *support], [*config[:2], *support[:1], *roots.values(), *tests],
        ))
    return topics


def discover_topics(
    files: dict[str, str], config: "WikiConfig", graph: SourceGraph, is_runtime: Callable[[str], bool],
) -> list[Topic]:
    """Return a stable, evidence-backed inventory, or leave small projects on the original planner."""
    runtime = tuple(sorted(path for path in files if is_runtime(path)))
    if len(runtime) < MIN_RUNTIME_FILES:
        return []
    runtime_set = set(runtime)
    modules = _discover_modules(files, runtime)
    incoming = defaultdict(list)
    outgoing = defaultdict(list)
    for source, target in graph.imports:
        if source in files and target in files:
            incoming[target].append(source)
            outgoing[source].append(target)
    routes = {path for path in runtime if _is_route(path, files[path])}
    routes.update(entry for module in modules for entry in module.entries)
    route_targets = {target for path in routes for target in outgoing[path] if target in runtime_set}

    articles = [
        topic for module in modules
        for topic in _module_topics(module, files, runtime_set, graph, incoming, outgoing, route_targets)
    ]
    configured = _configured_topics(config.modules, files, runtime_set, graph, incoming, route_targets, as_flow=False)
    configured += _configured_topics(config.flows, files, runtime_set, graph, incoming, route_targets, as_flow=True)
    guides = _guide_topics(files)
    docs = [path for path in ("README.md", "readme.md", "package.json", "pyproject.toml") if path in files]
    entries = [path for path in config.entry_files if path in files]
    ranked = _rank_files(runtime, graph, incoming, route_targets)
    overviews = [topic.seed_paths[0] for topic in articles if topic.kind == "module" and topic.seed_paths]
    scope = [*runtime, *docs, *entries]

    workspaces = {path: module.path for module in modules for path in module.files}
    boundaries = {}
    for source, target in graph.imports:
        left, right = workspaces.get(source), workspaces.get(target)
        if left and right and left != right:
            boundaries.setdefault((left, right), (source, target))
    boundary_paths = [path for pair in boundaries.values() for path in pair]
    overview = _topic(
        "project-overview", "project", "项目全貌", "项目概览",
        "项目解决什么问题，有哪些使用场景和模块，从哪里开始阅读？", "overview", scope,
        [*entries, *docs[:1], *overviews, *ranked],
    )
    architecture = _topic(
        "project-architecture", "project", "项目全貌", "架构与模块依赖",
        "运行入口、模块边界、跨模块调用及共享依赖如何组成实际架构？", "architecture", scope,
        [*entries, *overviews[:3], *boundary_paths, *ranked],
    )
    return [overview, architecture, *articles, *configured, *guides]
