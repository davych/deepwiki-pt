import asyncio
import json
import time
from urllib.parse import parse_qs, urlsplit

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from starlette.testclient import TestClient

from deepwiki.project import Project
from deepwiki.web import create_app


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
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        state = client.get("/api/state").json()
        if state["sync"]["state"] != "running":
            assert state["sync"]["state"] == expected, state["sync"]
            return state
        time.sleep(0.01)
    raise AssertionError("Sync did not finish")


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
    app = create_app(project, provider_factory=lambda *_: model)
    with TestClient(app, base_url=project.url) as client:
        assert "DeepWiki" in client.get("/").text
        assert client.get("/api/state").json()["publication"] is None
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
