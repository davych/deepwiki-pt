import json
from pathlib import PurePosixPath
import re
from types import SimpleNamespace

from deepwiki.graph import analyze_sources
from deepwiki.wiki_coverage import discover_topics


def _runtime(path: str) -> bool:
    return PurePosixPath(path).suffix in {".ts", ".tsx"} and not path.endswith(".test.ts")


def _discover(files: dict[str, str], *, flows=None, entry_files=()):
    graph = analyze_sources(files, lambda: None)
    config = SimpleNamespace(entry_files=entry_files, modules={}, flows=flows or {})
    return discover_topics(files, config, graph, _runtime)


def _workspace_files() -> dict[str, str]:
    files = {
        "package.json": json.dumps({"workspaces": ["apps/*", "packages/*"], "scripts": {"build": "tsc"}}),
        "README.md": "# Project\n",
        ".github/workflows/ci.yml": "name: CI\n",
        "packages/http/package.json": '{"name":"@project/http","exports":"./src/index.ts"}',
        "packages/http/src/index.ts": "export { request } from './client'\n",
        "packages/http/src/client.ts": "export function request() { return Promise.resolve() }\n",
        "packages/http/src/useAuth.ts": "export function useAuth() { return true }\n",
        "packages/http/src/requestErrors.ts": "export const requestErrors = ['timeout']\n",
        "packages/ui/package.json": '{"name":"@project/ui","exports":"./src/index.ts"}',
        "packages/ui/src/index.ts": "export { Button } from './Button'\n",
        "packages/ui/src/Button.tsx": "export function Button() { return <button/> }\n",
        "packages/ui/src/theme.css": ":root { --accent: green; }\n",
    }
    for app in ("ops", "staff", "store"):
        folder = f"apps/{app}"
        files[f"{folder}/package.json"] = json.dumps({"name": f"@project/{app}"})
        areas = ("orders", "reports", "support", "tasks")
        imports = []
        routes = []
        for area in areas:
            label = area.title()
            imports.append(f"import {label} from './pages/{area}/{label}Page'\n")
            routes.append(f'<Route path="/{area}" element={{<{label}/>}}/>')
            files[f"{folder}/src/pages/{area}/{label}Page.tsx"] = (
                f"import {{load{label}}} from '../../features/{area}/load'\n"
                f"export default function {label}Page() {{ return <span>{{load{label}()}}</span> }}\n"
            )
            files[f"{folder}/src/features/{area}/load.ts"] = f"export function load{label}() {{ return '{app}' }}\n"
        files[f"{folder}/src/App.tsx"] = "".join(imports) + f"export function App() {{ return <Routes>{''.join(routes)}</Routes> }}\n"
        files[f"{folder}/src/pages/legacy/UnroutedPage.tsx"] = "export const UnroutedPage = () => <span/>;\n"
        files[f"{folder}/src/pages/orders/OrdersPage.test.ts"] = "import './OrdersPage'; test('holds order', () => {});\n"
    return files


def test_discovers_routed_business_scopes_and_preserves_shared_and_configured_topics():
    files = _workspace_files()
    exact = ("apps/ops/src/pages/orders/OrdersPage.tsx", "apps/staff/src/pages/support/SupportPage.tsx")
    topics = _discover(files, flows={"交接": exact})
    ids = {topic.page_id for topic in topics}
    assert len(topics) == len(ids) > 8
    assert all(len(page_id) <= 48 and re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", page_id) for page_id in ids)
    assert all(1 <= len(topic.seed_paths) <= 6 and set(topic.seed_paths) <= set(topic.scope_paths) <= files.keys() for topic in topics)
    assert [topic.kind for topic in topics[:2]] == ["overview", "architecture"]

    for app in ("ops", "staff", "store"):
        owned = [topic for topic in topics if topic.group_title == f"@project/{app}"]
        features = {topic.title: topic for topic in owned if topic.kind == "feature"}
        assert set(features) == {"Orders", "Reports", "Support", "Tasks"}
        paths = features["Orders"].scope_paths
        assert f"apps/{app}/src/pages/orders/OrdersPage.tsx" in paths
        assert f"apps/{app}/src/features/orders/load.ts" in paths
        assert f"apps/{app}/src/pages/orders/OrdersPage.test.ts" in paths
        assert not any(path.endswith("UnroutedPage.tsx") for path in paths)
        assert set(features["Orders"].owned_paths) == {
            f"apps/{app}/src/pages/orders/OrdersPage.tsx", f"apps/{app}/src/features/orders/load.ts",
        }

    transport = next(topic for topic in topics if topic.title == "Request Transport Auth And Errors")
    assert "packages/http/src/client.ts" in transport.seed_paths
    assert "packages/http/src/requestErrors.ts" in transport.scope_paths
    theme = next(topic for topic in topics if topic.title == "UI Components And Theme")
    assert "packages/ui/src/theme.css" in theme.seed_paths
    configured = next(topic for topic in topics if topic.title == "交接")
    assert configured.seed_paths == exact
    assert set(configured.owned_paths) == set(exact)
    assert {topic.page_id for topic in topics if topic.kind == "guide"} == {"development-and-delivery", "testing-and-validation"}


def test_inventory_is_stable_and_retains_features_without_a_known_router():
    files = _workspace_files()
    files["apps/ops/src/App.tsx"] = "export function App() { return null }\n"
    topics = _discover(files)
    assert topics == _discover(dict(reversed(list(files.items()))))
    assert any(topic.group_title == "@project/ops" and topic.title == "Legacy" for topic in topics)


def test_small_repository_uses_original_planner():
    assert _discover({"main.ts": "export function run() { return true }"}) == []


def test_manually_configured_entry_has_priority_in_overview_and_architecture():
    files = _workspace_files()
    entry = "docs/start-workspace.md"
    files[entry] = "# Project workflow entry\n"

    topics = _discover(files, entry_files=(entry, "missing.ts"))

    assert all(topic.seed_paths[0] == entry and entry in topic.scope_paths for topic in topics[:2])
    assert not any("missing.ts" in topic.scope_paths for topic in topics)
