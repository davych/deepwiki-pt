import asyncio
import json
import time
from threading import Event
from urllib.parse import parse_qs, urlsplit

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from starlette.testclient import TestClient

from deepwiki import provider as providers
from deepwiki.build import BUILD_ID
from deepwiki.project import Project
from deepwiki.provider import ProviderError
from deepwiki.storage import Store
from deepwiki.web import create_app
from deepwiki.wiki import WikiBuild


PANEL = {"X-DeepWiki-Request": "panel"}
ORDER = "src/orders/cancel.ts"
STOCK = "src/inventory/release.ts"
TEST = "tests/cancel.test.ts"


class TestModel:
    __test__ = False

    def __init__(self):
        self.invalid_evidence = False

    def generate(self, prompt, schema, *, cancel=None):
        task = json.loads(prompt)
        if task["task"] == "plan_wiki":
            return {
                "pages": [{
                    "page_id": "cancel-order",
                    "title": "取消订单",
                    "summary": "从取消请求到释放库存",
                    "question": "取消订单后什么时候释放库存？",
                    "source_paths": [ORDER, STOCK, TEST],
                    "related_page_ids": [],
                }],
                "glossary": [],
            }
        references = [
            item["id"] for item in task["evidence"] if item["path"] in {ORDER, STOCK, TEST}
        ]
        return {
            "page_id": "cancel-order",
            "summary": "取消订单触发库存预占释放。",
            "sections": [{
                "heading": "事件触发",
                "body": "取消时发布 `OrderCancelled`。库存监听到事件后释放预占。",
                "evidence_ids": ["E999"] if self.invalid_evidence else references,
            }],
            "related_page_ids": [],
        }


def _write(root, relative, content):
    file = root / relative
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(content, encoding="utf-8")


def _published(client, expected="succeeded"):
    accepted = client.post("/api/sync", headers=PANEL)
    assert accepted.status_code == 202
    return _wait_for_sync(client, expected)


def _wait_for_sync(client, expected="succeeded"):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        state = client.get("/api/state").json()
        if state["sync"]["state"] != "running":
            assert state["sync"]["state"] == expected, state["sync"]
            return state
        time.sleep(0.01)
    raise AssertionError("Sync did not finish")


def test_sync_can_pause_after_indexing_and_continue_through_the_panel_api(tmp_path):
    root = tmp_path / "staged-shop"
    root.mkdir()
    for path in [ORDER, STOCK, TEST]:
        _write(root, path, "export const order = true;\n")
    project = Project.open(root, initialize=True, data_root=tmp_path / "data")
    model = TestModel()
    calls = []

    def make_provider(*_args, **_kwargs):
        calls.append("provider")
        return model

    app = create_app(project, provider_factory=make_provider, embedding_resolver=lambda _: None)
    with TestClient(app, base_url=project.url) as client:
        assert client.post("/api/sync/resume", headers=PANEL).status_code == 409
        assert client.post("/api/sync?stage=invalid", headers=PANEL).status_code == 400
        assert client.post("/api/sync/resume").status_code == 403
        accepted = client.post("/api/sync?stage=index", headers=PANEL)
        assert accepted.status_code == 202
        snapshot_id = accepted.json()["snapshot_id"]
        paused = _wait_for_sync(client, "paused")
        assert paused["publication"] is None
        assert paused["sync"]["snapshot_id"] == snapshot_id
        assert paused["sync"]["resumable"] is True
        assert paused["sync"]["indexed"] is False
        assert calls == []
        resumed = client.post("/api/sync/resume", headers=PANEL)
        assert resumed.status_code == 202
        assert resumed.json()["snapshot_id"] == snapshot_id
        completed = _wait_for_sync(client)
        assert completed["publication"]["snapshot_id"] == snapshot_id
        assert completed["sync"]["resumable"] is False


def test_context_exhaustion_pauses_and_resume_reuses_completed_planning(tmp_path):
    root = tmp_path / "context-shop"
    root.mkdir()
    for path in [ORDER, STOCK, TEST]:
        _write(root, path, "export const order = true;\n")
    project = Project.open(root, initialize=True, data_root=tmp_path / "data")

    class ContextModel(TestModel):
        def __init__(self):
            super().__init__()
            self.fail_writing = True
            self.tasks = []

        def generate(self, prompt, schema, *, cancel=None):
            task = json.loads(prompt)["task"]
            self.tasks.append(task)
            if self.fail_writing and task == "write_wiki_page":
                raise ProviderError("context_exceeded", "Ollama 生成未能在上下文长度内完成。")
            return super().generate(prompt, schema, cancel=cancel)

    model = ContextModel()
    app = create_app(project, provider_factory=lambda *_, **__: model, embedding_resolver=lambda _: None)
    with TestClient(app, base_url=project.url) as client:
        accepted = client.post("/api/sync", headers=PANEL)
        assert accepted.status_code == 202
        paused = _wait_for_sync(client, "paused")
        assert paused["sync"]["error_category"] == "context_exceeded"
        assert paused["sync"]["resumable"] is True
        assert paused["publication"] is None
        model.fail_writing = False
        resumed = client.post("/api/sync/resume", headers=PANEL)
        assert resumed.status_code == 202
        completed = _wait_for_sync(client)
        assert completed["publication"]["snapshot_id"] == accepted.json()["snapshot_id"]
        assert model.tasks == ["plan_wiki", "write_wiki_page", "write_wiki_page"]


async def _call_mcp(app, project):
    url = project.url + "/mcp"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), timeout=5) as client:
        async with streamable_http_client(url, http_client=client) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                assert {tool.name for tool in tools.tools} == {"list_wiki_pages", "read_wiki_page", "search_code"}
                index = await session.call_tool("list_wiki_pages")
                assert not index.isError
                snapshot_id = index.structuredContent["snapshot_id"]
                page = await session.call_tool("read_wiki_page", {"snapshot_id": snapshot_id, "page_id": "cancel-order"})
                assert not page.isError
                assert "OrderCancelled" in page.structuredContent["sections"][0]["body"]
                assert page.structuredContent["sections"][0]["evidence"][0]["url"].startswith(project.url + "/?")
                for query, expected_path in [("OrderCancelled", ORDER), ("UndocumentedNeedle", "src/hidden.py")]:
                    found = await session.call_tool("search_code", {"snapshot_id": snapshot_id, "query": query})
                    assert not found.isError
                    assert expected_path in {match["path"] for match in found.structuredContent["matches"]}
                    assert all(match["url"].startswith(project.url + "/?") for match in found.structuredContent["matches"])
                return snapshot_id


def test_sync_markdown_search_and_mcp_share_a_published_snapshot(tmp_path):
    root = tmp_path / "shop"
    root.mkdir()
    _write(root, ORDER, "export function cancel() { bus.emit('OrderCancelled'); }\n")
    _write(root, STOCK, "bus.on('OrderCancelled', releaseInventory);\n")
    _write(root, TEST, "test('releases inventory', () => cancel());\n")
    _write(root, "removed.md", "OldOnlyMarker\n")
    _write(root, ".env", "SECRET_FIXTURE_MARKER=not captured\n")
    project = Project.open(root, initialize=True, data_root=tmp_path / "data")
    config = root / ".deepwiki.toml"
    config.write_text(config.read_text() + f'\n"取消订单" = ["{ORDER}", "{STOCK}", "{TEST}"]\n')
    configured = config.read_bytes()
    assert Project.open(root, initialize=True, data_root=tmp_path / "data") == project
    assert config.read_bytes() == configured

    model = TestModel()
    app = create_app(project, provider_factory=lambda *_, **__: model, embedding_resolver=lambda _: None)
    with TestClient(app, base_url=project.url) as client:
        assert "DeepWiki" in client.get("/").text
        initial_state = client.get("/api/state").json()
        assert initial_state["publication"] is None
        assert initial_state["project"]["config_path"] == str(project.root / ".deepwiki.toml")
        assert initial_state["project"]["database_path"] == str(project.database)
        assert client.get("/mcp").status_code == 404
        first = _published(client)
        first_id = first["publication"]["snapshot_id"]
        assert first["publication"]["file_count"] == 4
        assert any(item["path"] == ".env" for item in first["publication"]["skipped"])

        _write(root, ORDER, "// updated\nexport function cancel() { bus.emit('OrderCancelled'); }\n")
        _write(root, "src/hidden.py", "UndocumentedNeedle = True\n")
        (root / "removed.md").unlink()
        second = _published(client)
        snapshot_id = second["publication"]["snapshot_id"]
        assert snapshot_id != first_id
        assert client.get("/api/search", params={"snapshot_id": snapshot_id, "query": "OldOnlyMarker"}).json() == []
        old_source = client.get("/api/source", params={"snapshot_id": first_id, "path": ORDER}).json()
        assert "// updated" not in old_source["text"]

        page = client.get("/api/page", params={"snapshot_id": snapshot_id, "page_id": "cancel-order"}).json()
        assert "<code>OrderCancelled</code>" in page["sections"][0]["body_html"]
        references = page["sections"][0]["evidence"]
        assert {ref["path"] for ref in references} == {ORDER, STOCK, TEST}
        for evidence in references:
            url = urlsplit(evidence["url"])
            parameters = {key: values[0] for key, values in parse_qs(url.query).items()}
            captured = client.get("/api/source", params=parameters).json()
            assert captured["path"] == evidence["path"]
            assert url.fragment == f"L{evidence['start_line']}"

        model.invalid_evidence = True
        assert _published(client, "failed")["publication"]["snapshot_id"] == snapshot_id
        assert client.put("/api/mcp", json={"enabled": True}).status_code == 403
        assert client.put("/api/mcp", headers={**PANEL, "Origin": "https://example.org"}, json={"enabled": True}).status_code == 403
        assert client.get("/api/state", headers={"Host": "other.example"}).status_code == 421
        assert client.put("/api/mcp", headers=PANEL, json={"enabled": True}).json()["url"] == project.url + "/mcp"
        assert asyncio.run(_call_mcp(app, project)) == snapshot_id
        assert client.put("/api/mcp", headers=PANEL, json={"enabled": False}).status_code == 200
        assert client.post("/mcp", json={}).status_code == 404

    another_root = tmp_path / "another"
    another_root.mkdir()
    another = Project.open(another_root, initialize=True, data_root=tmp_path / "data")
    assert another.port != project.port
    assert another.database != project.database
    with TestClient(create_app(another), base_url=another.url) as client:
        assert client.get("/api/state").json()["publication"] is None
        assert client.get("/mcp").status_code == 404


def test_wiki_navigation_keeps_groups_and_flat_snapshots(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    project = Project.open(root, initialize=True, data_root=tmp_path / "data")
    store = Store(project.database)
    cancel = Event()
    group = {"group_id": "order-app", "group_title": "订单应用"}
    page = {
        "page_id": "orders", "title": "取消订单", "summary": "订单更新与库存释放。", "related_page_ids": [],
        "sections": [{
            "heading": "入口", "body": "修改订单状态。",
            "evidence": [{"path": ORDER, "start_line": 1, "end_line": 1}],
        }],
    }
    flow = [{"label": "读取订单", "path": ORDER, "start_line": 1, "end_line": 1}]
    for snapshot, data in [("legacy", page), ("grouped", {**page, **group, "flow": flow})]:
        store.stage(snapshot, {ORDER: "export const order = {};\n"}, [], cancel)
        store.publish(snapshot, WikiBuild([data], [], [], {}), cancel)

    with TestClient(create_app(project), base_url=project.url) as client:
        summary = {key: page[key] for key in ("page_id", "title", "summary")}
        assert client.get("/api/state").json()["pages"] == [{**summary, **group}]
        current = client.get("/api/page", params={"snapshot_id": "grouped", "page_id": "orders"}).json()
        assert current["navigation"] == [{**summary, **group}]
        assert current["flow"] == flow
        historical = client.get("/api/page", params={"snapshot_id": "legacy", "page_id": "orders"}).json()
        assert historical["navigation"] == [summary]
        assert "group_id" not in historical


def test_settings_migrate_and_configure_each_llm_task(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    project = Project.open(root, initialize=True, data_root=tmp_path / "data")
    codex_path = "/opt/local/bin/codex"
    unconfigured = {"provider": "", "model": "", "effort": "default"}
    local = {"provider": "ollama", "model": "local:latest", "effort": "default"}
    local_with_thinking = {**local, "effort": "on"}
    cloud = {"provider": "codex", "model": "cloud-model", "effort": "high"}
    cloud_models = [{"name": "cloud-model", "efforts": ["low", "high"], "default_effort": "low"}]
    local_models = [{"name": "local:latest", "efforts": ["none", "on"], "default_effort": "on"}]
    probes = []
    cli_checks = []

    def make_provider(path, model, run_root, *, provider, effort):
        assert path == codex_path
        assert run_root == project.run_root

        class ConfiguredProvider:
            def discover(self):
                cli_checks.append(provider)
                return {"codex_path": path, "version": "1.0.0"}

            def available_models(self):
                return cloud_models if provider == "codex" else local_models

            def probe(self):
                probes.append({"provider": provider, "model": model, "effort": effort})
                return {"available": True}

        return ConfiguredProvider()

    app = create_app(project, provider_factory=make_provider, embedding_resolver=lambda _: None)
    with TestClient(app, base_url=project.url) as client:
        assert client.get("/api/settings").json() == {
            "codex_path": "", "planning": unconfigured, "writing": unconfigured,
        }

        legacy = {"codex_path": codex_path, "model": "local:latest"}
        (project.data_root / "settings.json").write_text(json.dumps(legacy), encoding="utf-8")
        assert client.get("/api/settings").json() == {
            "codex_path": codex_path, "planning": local, "writing": local,
        }

        configured = {"codex_path": codex_path, "planning": cloud, "writing": local_with_thinking}
        saved = client.put("/api/settings", headers=PANEL, json=configured)
        assert saved.status_code == 200, saved.json()
        assert client.get("/api/settings").json() == configured

        for provider, models in [("codex", cloud_models), ("ollama", local_models)]:
            discovered = client.get("/api/provider", params={"provider": provider})
            assert discovered.status_code == 200
            assert discovered.json()["models"] == models
            assert ("cli" in discovered.json()) == (provider == "codex")
        assert client.get("/api/provider").json() == {
            "cli": {"codex_path": codex_path, "version": "1.0.0"},
        }
        assert cli_checks == ["codex", ""]
        assert client.get("/api/provider", params={"provider": "unknown"}).status_code == 400

        for task in ("planning", "writing"):
            probe = client.post("/api/provider/probe", headers=PANEL, json={"task": task})
            assert probe.status_code == 200
            assert probe.json()["available"]
        assert probes == [cloud, local_with_thinking]
        assert client.post("/api/provider/probe", headers=PANEL, json={"task": "unknown"}).status_code == 400

        for invalid_settings in (
            {**configured, "writing": {**local, "provider": "unknown"}},
            {**configured, "writing": {**local_with_thinking, "model": ""}},
            {**configured, "planning": {**cloud, "effort": "on"}},
            {**configured, "codex_path": "/\ud800"},
        ):
            response = client.put("/api/settings", headers=PANEL, content=json.dumps(invalid_settings))
            assert response.status_code == 400
        assert client.get("/api/settings").json() == configured


def test_ollama_discovery_does_not_inspect_codex(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    project = Project.open(root, initialize=True, data_root=tmp_path / "data")

    def unexpected_cli(_self, *args, **kwargs):
        raise AssertionError("Ollama discovery must not inspect Codex CLI")

    def local_models(method, path, data=None):
        if (method, path) == ("GET", "/api/tags"):
            return {"models": [{"name": "local:latest"}]}
        assert (method, path, data) == ("POST", "/api/show", {"model": "local:latest"})
        return {}

    monkeypatch.setattr(providers.CodexProvider, "discover", unexpected_cli)
    monkeypatch.setattr(providers, "_ollama_json", local_models)
    monkeypatch.setenv("PATH", "")
    local = {"provider": "ollama", "model": "local:latest", "effort": "default"}
    with TestClient(create_app(project), base_url=project.url) as client:
        saved = client.put("/api/settings", headers=PANEL, json={
            "codex_path": "/missing/codex", "planning": local, "writing": local,
        })
        assert saved.status_code == 200
        discovered = client.get("/api/provider", params={"provider": "ollama"})
        assert discovered.status_code == 200
        assert discovered.json() == {"models": [{"name": "local:latest", "efforts": ["default"]}]}


def test_panel_shutdown_protects_active_sync_and_preserves_publication(tmp_path):
    root = tmp_path / "shop"
    root.mkdir()
    _write(root, ORDER, "export function cancel() { bus.emit('OrderCancelled'); }\n")
    _write(root, STOCK, "bus.on('OrderCancelled', releaseInventory);\n")
    _write(root, TEST, "test('releases inventory', () => cancel());\n")
    project = Project.open(root, initialize=True, data_root=tmp_path / "data")
    model = TestModel()
    entered = Event()
    release = Event()
    stopped = Event()
    shutdown_headers = {**PANEL, "Authorization": "Bearer fixture-shutdown-token"}
    app = create_app(
        project, provider_factory=lambda *_, **__: model,
        shutdown_token="fixture-shutdown-token", on_shutdown=stopped.set,
        embedding_resolver=lambda _: None,
    )

    with TestClient(app, base_url=project.url) as client:
        health = client.get("/api/health").json()
        assert health["build_id"] == BUILD_ID
        assert health["can_shutdown"] is True
        assert client.post("/api/shutdown", headers=PANEL).status_code == 403
        foreign_headers = {**shutdown_headers, "Origin": "https://example.org"}
        assert client.post("/api/shutdown", headers=foreign_headers).status_code == 403
        first_id = _published(client)["publication"]["snapshot_id"]

        generate = model.generate

        def pause_generation(prompt, schema, *, cancel):
            entered.set()
            assert release.wait(5)
            return generate(prompt, schema, cancel=cancel)

        model.generate = pause_generation
        second = client.post("/api/sync", headers=PANEL)
        assert second.status_code == 202
        try:
            assert entered.wait(5)
            assert client.post("/api/shutdown", headers=shutdown_headers).status_code == 409
            assert not stopped.is_set()
            state = client.get("/api/state").json()
            assert state["sync"]["state"] == "running"
            assert state["publication"]["snapshot_id"] == first_id
        finally:
            release.set()

        _wait_for_sync(client)
        second_id = client.get("/api/state").json()["publication"]["snapshot_id"]
        assert second_id == second.json()["snapshot_id"]

        shutdown = client.post("/api/shutdown", headers=shutdown_headers)
        assert shutdown.status_code == 202
        assert shutdown.json() == {"stopping": True}
        assert stopped.is_set()
        assert client.post("/api/sync", headers=PANEL).status_code == 409

    reopened = Project.open(root, data_root=project.data_root)
    assert reopened.url == project.url
    with TestClient(create_app(reopened), base_url=reopened.url) as client:
        assert client.get("/api/state").json()["publication"]["snapshot_id"] == second_id
        assert client.get("/api/health").json()["can_shutdown"] is False
