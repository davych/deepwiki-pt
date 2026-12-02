import asyncio
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, call
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from starlette.testclient import TestClient

from deepwiki import semantic, wiki
from deepwiki.embedding import EmbeddingError
from deepwiki.graph import analyze_sources
from deepwiki.project import Project
from deepwiki.storage import PublicationCancelled, Store
from deepwiki.sync import Sync
from deepwiki.web import create_app
from deepwiki.wiki import WikiBuild
from deepwiki.wiki_coverage import Topic


ORDER = "src/orders/cancel.ts"
INVENTORY = "src/inventory/release.ts"
SYMBOL = "cancelOrder"
LITERAL_CALL = "sendCancellation();"
QUESTION = "取消订单以后，哪些预占商品会重新可卖？"
ORDER_SOURCE = "export function cancelOrder() {\n  sendCancellation();\n}\n"
INVENTORY_SOURCE = "\nexport function releaseInventory() {\n  restoreHeldUnits();\n}\n"
SOURCES = {ORDER: ORDER_SOURCE, INVENTORY: INVENTORY_SOURCE}


class FakeEmbedder:
    name = "test-embed:latest"
    dimensions = 3

    def __init__(self, digest: str = "a" * 64) -> None:
        self.digest = digest
        self.documents: list[tuple[str, ...]] = []
        self.queries: list[tuple[str, ...]] = []

    def embed(self, texts: list[str], *, query: bool = False) -> list[tuple[float, ...]]:
        if query:
            self.queries.append(tuple(texts))
            return [(1.0, 0.0, 0.0) for _ in texts]
        self.documents.append(tuple(texts))
        return [
            (1.0, 0.0, 0.0) if "restoreHeldUnits()" in text else (0.0, 1.0, 0.0)
            for text in texts
        ]


def _publish(store: Store, snapshot_id: str, sources: dict[str, str]) -> None:
    graph = analyze_sources(sources, lambda: None)
    cancel = Event()
    store.stage(snapshot_id, sources, [], cancel)
    store.publish(snapshot_id, WikiBuild([], [], graph.imports, graph.symbols), cancel)


def _cancellation_draft(request: dict) -> dict:
    return {
        "page_id": request["page"]["page_id"],
        "summary": "Cancelling an order starts the order workflow.",
        "sections": [{
            "heading": "Cancellation",
            "body": "An order cancellation starts the workflow.",
            "evidence_ids": [span["id"] for span in request["evidence"]],
        }],
        "related_page_ids": [],
    }


@pytest.fixture
def indexed_store(tmp_path: Path):
    store = Store(tmp_path / "project.sqlite3")
    embedder = FakeEmbedder()
    resolver = Mock(return_value=embedder)
    index = semantic.SemanticIndex(store, resolver)
    _publish(store, "first", SOURCES)
    assert index.build("first", Event())
    return store, embedder, resolver, index


def test_exact_symbol_and_path_skip_model_resolution(indexed_store):
    store, embedder, resolver, index = indexed_store
    resolver.reset_mock()

    for query in (SYMBOL, ORDER):
        assert index.search_code("first", query) == store.search_code("first", query)
        assert index.search_code("first", query)[0]["path"] == ORDER
    resolver.assert_not_called()
    assert embedder.queries == []


def test_literal_match_outranks_semantic_and_source_excerpt_uses_original_lines(indexed_store):
    _, embedder, resolver, index = indexed_store
    exact, related, *_ = index.search_code("first", LITERAL_CALL)

    assert (exact["path"], exact["match_line"]) == (ORDER, 2)
    assert related["match_type"] == "semantic"
    assert related["snapshot_id"] == "first"
    assert (related["path"], related["start_line"], related["end_line"]) == (INVENTORY, 2, 4)
    assert related["text"] == INVENTORY_SOURCE.strip("\n")
    location = urlsplit(related["url"])
    assert parse_qs(location.query) == {"snapshot_id": ["first"], "path": [INVENTORY]}
    assert location.fragment == "L2"
    assert embedder.queries == [(LITERAL_CALL,)]
    assert resolver.call_args_list == [call(None), call(embedder.name), call(embedder.name)]


def test_wiki_evidence_batches_questions_and_excludes_out_of_scope_passages(indexed_store):
    _, embedder, _, index = indexed_store
    alternate_question = "这份订单取消以后会恢复库存吗？"
    allowed, excluded = index.wiki_evidence(
        "first", [QUESTION, alternate_question], [{INVENTORY}, {ORDER}], Event(),
    )

    assert allowed == [(INVENTORY, 2, 4, "2 | export function releaseInventory() {\n3 |   restoreHeldUnits();\n4 | }")]
    assert excluded == []
    assert embedder.queries == [(QUESTION, alternate_question)]


def test_unchanged_files_reuse_embeddings_and_changed_sources_isolate_snapshots(indexed_store):
    store, embedder, _, index = indexed_store
    _publish(store, "identical", SOURCES)
    assert index.build("identical", Event())
    assert len(embedder.documents) == 1

    modified_source = INVENTORY_SOURCE.replace("restoreHeldUnits()", "moveHeldUnitsToReview()")
    _publish(store, "modified", {**SOURCES, INVENTORY: modified_source})
    assert index.build("modified", Event())
    changed_passage, = embedder.documents[1]
    assert changed_passage.startswith(f"{INVENTORY}\n")
    assert "moveHeldUnitsToReview()" in changed_passage
    assert len(embedder.documents) == 2

    for snapshot_id in ("first", "identical"):
        old_result = index.search_code(snapshot_id, QUESTION)[0]
        assert old_result["snapshot_id"] == snapshot_id
        assert old_result["text"] == INVENTORY_SOURCE.strip("\n")
    assert index.search_code("modified", QUESTION) == []
    assert store.read_source("modified", INVENTORY)["text"] == modified_source


def test_new_compiler_outputs_do_not_reuse_standalone_javascript_for_semantic_search(tmp_path):
    store = Store(tmp_path / "project.sqlite3")
    index = semantic.SemanticIndex(store, Mock(return_value=FakeEmbedder()))
    javascript = "src/main.js"
    typescript = "src/main.ts"
    declaration = "src/main.d.ts"

    _publish(store, "standalone", {javascript: INVENTORY_SOURCE})
    assert index.build("standalone", Event())
    assert index.search_code("standalone", QUESTION)[0]["path"] == javascript

    _publish(store, "typed", {
        javascript: INVENTORY_SOURCE,
        typescript: INVENTORY_SOURCE.replace("releaseInventory()", "releaseInventory(): void"),
        declaration: "export declare function releaseInventory(): void;\n",
    })
    assert index.build("typed", Event())

    hits = index.search_code("typed", QUESTION)
    assert [hit["path"] for hit in hits if hit["match_type"] == "semantic"] == [typescript]
    assert index.search_code("standalone", QUESTION)[0]["path"] == javascript
    assert index.search_code("typed", javascript, limit=1)[0]["path"] == javascript
    assert index.search_code("typed", "releaseInventory", limit=1)[0]["path"] == typescript


def test_old_snapshot_keeps_exact_fallback_even_if_identical_content_is_indexed(indexed_store):
    store, embedder, resolver, index = indexed_store
    _publish(store, "old-format", SOURCES)
    resolver.reset_mock()

    assert index.search_code("old-format", SYMBOL) == store.search_code("old-format", SYMBOL)
    assert index.search_code("old-format", QUESTION) == []
    assert embedder.queries == []
    resolver.assert_not_called()


@pytest.mark.parametrize("replacement_digest", [None, "b" * 64], ids=["unavailable", "digest-changed"])
def test_missing_or_replaced_model_falls_back_to_exact_without_embedding(indexed_store, replacement_digest):
    store, embedder, resolver, index = indexed_store
    resolved_model = FakeEmbedder(replacement_digest) if replacement_digest else None
    resolver.reset_mock()
    resolver.return_value = resolved_model

    assert index.search_code("first", LITERAL_CALL) == store.search_code("first", LITERAL_CALL)
    assert index.wiki_evidence("first", [QUESTION], [{INVENTORY}], Event()) == [[]]
    assert embedder.queries == []
    if resolved_model is not None:
        assert resolved_model.queries == []
    assert resolver.call_args_list == [call(embedder.name), call(embedder.name)]


def test_service_failure_during_query_falls_back_to_exact(indexed_store, monkeypatch):
    store, embedder, _, index = indexed_store
    failed_embed = Mock(side_effect=EmbeddingError("embedding service unavailable"))
    monkeypatch.setattr(embedder, "embed", failed_embed)

    assert index.search_code("first", LITERAL_CALL) == store.search_code("first", LITERAL_CALL)
    failed_embed.assert_called_once_with([LITERAL_CALL], query=True)


def test_model_digest_change_before_commit_does_not_expose_vectors(tmp_path):
    store = Store(tmp_path / "project.sqlite3")
    _publish(store, "before", SOURCES)
    embedder = FakeEmbedder()
    replacement = FakeEmbedder(digest="b" * 64)
    resolver = Mock(side_effect=[embedder, replacement])
    index = semantic.SemanticIndex(store, resolver)

    assert not index.build("before", Event())
    assert resolver.call_args_list == [call(None), call(embedder.name)]
    assert index.search_code("before", SYMBOL) == store.search_code("before", SYMBOL)
    assert index.search_code("before", QUESTION) == []

    resolver.side_effect = None
    resolver.return_value = embedder
    assert index.build("before", Event())
    assert len(embedder.documents) == 1


def test_cancellation_mid_build_never_exposes_partial_index(indexed_store, monkeypatch):
    store, embedder, _, index = indexed_store
    cancel = Event()
    sources = {
        ORDER: ORDER_SOURCE.replace("sendCancellation()", "enqueueCancellation()"),
        INVENTORY: INVENTORY_SOURCE.replace("restoreHeldUnits();", "restoreHeldUnits();\n  auditInventory();"),
    }
    _publish(store, "cancelled", sources)
    monkeypatch.setattr(semantic, "BATCH_SIZE", 1)
    embed = embedder.embed
    original_batch_count = len(embedder.documents)

    def cancel_second_document_batch(texts, *, query=False):
        result = embed(texts, query=query)
        if len(embedder.documents) == original_batch_count + 2:
            cancel.set()
        return result

    with monkeypatch.context() as patches:
        patches.setattr(embedder, "embed", cancel_second_document_batch)
        with pytest.raises(PublicationCancelled):
            index.build("cancelled", cancel)

    interrupted_batches = embedder.documents[original_batch_count:]
    assert len(interrupted_batches) == 2
    assert index.search_code("cancelled", SYMBOL) == store.search_code("cancelled", SYMBOL)
    assert index.search_code("cancelled", QUESTION) == []
    assert index.search_code("first", QUESTION)[0]["path"] == INVENTORY
    assert index.build("cancelled", Event())
    assert embedder.documents[original_batch_count + 2:] == interrupted_batches
    assert "auditInventory()" in index.search_code("cancelled", QUESTION)[0]["text"]


@pytest.mark.parametrize("embedding", ["ready", "unsupported", "service-error"])
def test_sync_supplies_staged_evidence_and_tolerates_embedding_failure(tmp_path, monkeypatch, embedding):
    root = tmp_path / "shop"
    for relative, source in SOURCES.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    project = Project.open(root, initialize=True, data_root=tmp_path / "data")
    store = Store(project.database)
    embedder = FakeEmbedder()
    failed_embed = Mock(side_effect=EmbeddingError("service unavailable"))
    if embedding == "service-error":
        monkeypatch.setattr(embedder, "embed", failed_embed)
    resolve = Mock(return_value=None if embedding == "unsupported" else embedder)
    index = semantic.SemanticIndex(store, resolve)
    retrieve = Mock(wraps=index.wiki_evidence)
    monkeypatch.setattr(index, "wiki_evidence", retrieve)

    topic = Topic("cancel-order", "shop", "Shop", "Cancel an order", QUESTION, "feature", tuple(SOURCES), (ORDER,))
    monkeypatch.setattr(wiki, "discover_topics", lambda *_: [topic])
    primary = [(ORDER, 1, 1, "1 | " + ORDER_SOURCE.splitlines()[0])]
    monkeypatch.setattr(wiki, "select_evidence", lambda *args, **kwargs: primary)

    def generate(prompt, schema, *, cancel=None):
        request = json.loads(prompt)
        if request["task"] == "plan_wiki_topics":
            # Sync already captured the files. The writer must see the old implementation.
            (root / INVENTORY).write_text("export const changedAfterCapture = true;\n", encoding="utf-8")
            return {"topics": [{"page_id": topic.page_id, "title": topic.title, "question": QUESTION}]}
        assert request["task"] == "write_wiki_topic"
        assert store.published() is None
        return {**_cancellation_draft(request), "flow": []}

    provider = Mock()
    provider.generate.side_effect = generate
    sync = Sync(project, store, lambda *args, **kwargs: provider, semantic=index)
    snapshot = sync.start()["snapshot_id"]
    status = sync.wait(5)
    assert status["state"] == "succeeded", status
    assert store.published()["snapshot_id"] == snapshot
    assert store.read_source(snapshot, INVENTORY)["text"] == INVENTORY_SOURCE
    page = store.read_page(snapshot, topic.page_id)
    sources = {ref["path"] for ref in page["sections"][0]["evidence"]}
    if embedding == "ready":
        assert embedder.documents
        retrieve.assert_called_once()
        assert retrieve.call_args.args[:3] == (snapshot, [f"{topic.title}\n{QUESTION}"], [set(SOURCES)])
        assert sources == {ORDER, INVENTORY}
        assert index.search_code(snapshot, QUESTION)[0]["path"] == INVENTORY
    else:
        resolve.assert_called_once_with(None)
        retrieve.assert_not_called()
        assert sources == {ORDER}
        assert index.search_code(snapshot, QUESTION) == []
        assert index.search_code(snapshot, SYMBOL)[0]["path"] == ORDER
        if embedding == "service-error":
            assert failed_embed.call_count == 2


@pytest.mark.parametrize("available", [True, False], ids=["indexed", "unavailable"])
def test_compact_wiki_uses_scoped_supplemental_evidence_or_falls_back(indexed_store, monkeypatch, available):
    _, _, _, index = indexed_store
    monkeypatch.setattr(wiki, "MAX_PAGE_EVIDENCE", 1)
    cancel = Event()
    config = SimpleNamespace(entry_files=(), modules={}, flows={})
    title = "Cancel an order"

    def retrieve(questions, scopes, stop):
        return index.wiki_evidence("first", questions, scopes, stop)

    callback = Mock(side_effect=retrieve if available else EmbeddingError("service unavailable"))

    def generate(prompt, schema, *, cancel=None):
        request = json.loads(prompt)
        if request["task"] == "plan_wiki":
            return {"pages": [{
                "page_id": "cancel-order",
                "title": title,
                "summary": "Cancelling an order triggers inventory changes.",
                "question": QUESTION,
                "source_paths": [ORDER, INVENTORY],
                "related_page_ids": [],
            }], "glossary": []}
        assert request["task"] == "write_wiki_page"
        return _cancellation_draft(request)

    provider = Mock()
    provider.generate.side_effect = generate
    build = wiki.build_wiki(SOURCES, config, provider, lambda *_: None, cancel, semantic_evidence=callback)

    callback.assert_called_once_with([f"{title}\n{QUESTION}"], [set(SOURCES)], cancel)
    refs = build.pages[0]["sections"][0]["evidence"]
    if available:
        assert [ref["path"] for ref in refs] == [ORDER, INVENTORY]
        assert refs[1] == {"path": INVENTORY, "start_line": 2, "end_line": 4}
    else:
        assert [ref["path"] for ref in refs] == [ORDER]


def test_http_mcp_search_uses_hybrid_retrieval_without_new_tools(tmp_path):
    root = tmp_path / "shop"
    root.mkdir()
    project = Project.open(root, initialize=True, data_root=tmp_path / "data")
    store = Store(project.database)
    _publish(store, "shop", SOURCES)
    embedder = FakeEmbedder()

    def resolve(tag_or_none: str | None) -> FakeEmbedder | None:
        return embedder if tag_or_none in (None, embedder.name) else None

    assert semantic.SemanticIndex(store, resolve).build("shop", Event())
    app = create_app(project, embedding_resolver=resolve)

    async def call_mcp():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, timeout=5) as client:
            async with streamable_http_client(project.url + "/mcp", http_client=client) as (read, write, _):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tools = await session.list_tools()
                    assert {tool.name for tool in tools.tools} == {"list_wiki_pages", "read_wiki_page", "search_code"}
                    response = await session.call_tool("search_code", {"snapshot_id": "shop", "query": QUESTION})
                    assert not response.isError
                    return response.structuredContent

    with TestClient(app, base_url=project.url) as client:
        assert client.put("/api/mcp", headers={"X-DeepWiki-Request": "panel"}, json={"enabled": True}).status_code == 200
        result = asyncio.run(call_mcp())
    assert result["snapshot_id"] == "shop"
    match = result["matches"][0]
    assert match["match_type"] == "semantic"
    assert match["path"] == INVENTORY
    assert match["text"] == INVENTORY_SOURCE.strip("\n")
    assert match["url"].startswith(project.url + "/?")
    assert embedder.queries == [(QUESTION,)]
