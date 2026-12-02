from math import hypot
from threading import Event

import pytest

from deepwiki import embedding, provider, semantic
from deepwiki.storage import Store
from deepwiki.wiki import WikiBuild


DIGEST = "a" * 64
QWEN = "qwen3-embedding:0.6b"
GENERIC = "bge-m3:latest"


def _details(architecture="bert", dimensions=3, capabilities=None):
    return {
        "model_info": {"general.architecture": architecture, f"{architecture}.embedding_length": dimensions},
        "capabilities": ["embedding"] if capabilities is None else capabilities,
    }


@pytest.fixture
def ollama(monkeypatch):
    monkeypatch.delenv("DEEPWIKI_EMBEDDING_MODEL", raising=False)
    models = {GENERIC: {"digest": DIGEST}, QWEN: {"digest": f"sha256:{DIGEST.upper()}"}}
    details = {GENERIC: _details(), QWEN: _details("qwen3", 1024)}
    calls = []

    def request(method, path, body=None, **kwargs):
        calls.append((method, path, body, kwargs))
        if path == "/api/show":
            return details[body["model"]]
        if path == "/api/embed":
            width = body.get("dimensions", 3)
            return {"embeddings": [[3, 4] + [0] * (width - 2) for _ in body["input"]]}
        raise AssertionError(path)

    monkeypatch.setattr(embedding, "_model_tags", lambda: models)
    monkeypatch.setattr(embedding, "_ollama_json", request)
    return models, details, calls


def test_default_qwen_and_query_instruction(ollama):
    _, _, calls = ollama
    embedder = embedding.discover_embedder()
    assert (embedder.name, embedder.digest, embedder.dimensions) == (QWEN, DIGEST, 256)
    texts = ["How does routing work?", "项目入口在哪里？"]
    documents = embedder.embed(texts)
    queries = embedder.embed(texts, query=True)
    assert documents == queries == [(0.6, 0.8) + (0.0,) * 254] * 2
    write_body = calls[1][2]
    query_body = calls[2][2]
    assert write_body == {
        "model": QWEN, "input": texts, "dimensions": 256, "truncate": True, "keep_alive": "5m",
    }
    assert query_body["input"] == [embedding.QWEN_QUERY_PREFIX + text for text in texts]
    assert calls[1][3]["timeout"] == embedding.EMBEDDING_TIMEOUT


def test_environment_selection_and_explicit_pinned_tag(monkeypatch, ollama):
    _, _, calls = ollama
    monkeypatch.setenv("DEEPWIKI_EMBEDDING_MODEL", "bge-m3")
    embedder = embedding.discover_embedder()
    assert (embedder.name, embedder.dimensions) == (GENERIC, 3)
    assert embedder.embed(["原样"], query=True) == [(0.6, 0.8, 0.0)]
    assert "dimensions" not in calls[-1][2]
    assert calls[-1][2]["input"] == ["原样"]
    assert embedding.discover_embedder(QWEN).name == QWEN
    assert embedding.discover_embedder("uninstalled") is None
    monkeypatch.setenv("DEEPWIKI_EMBEDDING_MODEL", "uninstalled")
    assert embedding.discover_embedder() is None


def test_discovery_filters_cloud_models_and_generation_only_models(ollama):
    models, details, calls = ollama
    models[QWEN]["remote_host"] = "https://example.org"
    details[GENERIC]["remote_model"] = "cloud-model"
    models["a-embed:cloud"] = {"digest": DIGEST}
    models["a-embed-remote:latest"] = {"digest": DIGEST, "remote_model": "other"}
    models["b-embed:latest"] = {"digest": DIGEST}
    details["b-embed:latest"] = _details(capabilities=["completion"])
    models["c-embed:latest"] = {"digest": "malformed"}
    assert embedding.discover_embedder() is None
    assert embedding.discover_embedder(QWEN) is None
    assert calls == [
        ("POST", "/api/show", {"model": "b-embed:latest"}, {}),
        ("POST", "/api/show", {"model": GENERIC}, {}),
    ]


def test_missing_dimension_metadata_can_be_discovered_from_native_response(ollama):
    _, details, calls = ollama
    details[GENERIC]["model_info"] = {}
    embedder = embedding.discover_embedder(GENERIC)
    assert embedder.dimensions == 3
    assert calls[-1][1] == "/api/embed"
    assert "dimensions" not in calls[-1][2]


def test_unavailable_service_disables_discovery(monkeypatch):
    def unavailable():
        raise provider.ProviderError("ollama_unavailable", "service down")

    monkeypatch.setattr(embedding, "_model_tags", unavailable)
    assert embedding.discover_embedder() is None


@pytest.mark.parametrize("rows", [[], [[1, 2]], [[True, 0, 1]], [[0, 0, 0]], [[float("nan"), 1, 0]], [[float("inf"), 1, 0]]])
def test_invalid_embedding_responses_are_rejected(monkeypatch, ollama, rows):
    embedder = embedding.discover_embedder(GENERIC)
    monkeypatch.setattr(embedding, "_ollama_json", lambda *args, **kwargs: {"embeddings": rows})
    with pytest.raises(embedding.EmbeddingError, match="Ollama returned"):
        embedder.embed(["private input"])


def test_qwen_can_trim_a_native_response_from_older_ollama(monkeypatch, ollama):
    embedder = embedding.discover_embedder()
    row = [5e-324] * 256 + [1] * (1024 - 256)
    monkeypatch.setattr(embedding, "_ollama_json", lambda *args, **kwargs: {"embeddings": [row]})
    vector, = embedder.embed(["query"], query=True)
    assert len(vector) == 256
    assert hypot(*vector) == pytest.approx(1)
    assert all(value == vector[0] for value in vector)


def test_rejects_a_changed_model_before_sending_text(ollama):
    models, _, calls = ollama
    embedder = embedding.discover_embedder()
    models[QWEN]["digest"] = "b" * 64
    with pytest.raises(embedding.EmbeddingError, match="changed"):
        embedder.embed(["private input"])
    assert all(path != "/api/embed" for _, path, _, _ in calls)


def test_rejects_a_model_changed_during_embedding(monkeypatch, ollama):
    models, _, _ = ollama
    embedder = embedding.discover_embedder(GENERIC)

    def retag(*args, **kwargs):
        models[GENERIC]["digest"] = "b" * 64
        return {"embeddings": [[1, 0, 0]]}

    monkeypatch.setattr(embedding, "_ollama_json", retag)
    with pytest.raises(embedding.EmbeddingError, match="changed"):
        embedder.embed(["private input"])


def test_provider_error_excludes_upstream_output(monkeypatch, ollama):
    embedder = embedding.discover_embedder(GENERIC)

    def error(*args, **kwargs):
        raise provider.ProviderError("ollama_response", "private input")

    monkeypatch.setattr(embedding, "_ollama_json", error)
    with pytest.raises(embedding.EmbeddingError, match="^Ollama could not generate local embeddings\\.$"):
        embedder.embed(["private input"])


def test_embedding_input_bounds(ollama):
    _, _, calls = ollama
    embedder = embedding.discover_embedder(GENERIC)
    assert embedder.embed([]) == []
    with pytest.raises(embedding.EmbeddingError, match="batch size"):
        embedder.embed(["x"] * (embedding.MAX_BATCH_SIZE + 1))
    with pytest.raises(embedding.EmbeddingError, match="Invalid embedding input"):
        embedder.embed(["x" * (embedding.MAX_TEXT_CHARS + 1)])
    with pytest.raises(embedding.EmbeddingError, match="batch exceeds"):
        embedder.embed(["x" * embedding.MAX_TEXT_CHARS] * embedding.MAX_BATCH_SIZE)
    assert all(path != "/api/embed" for _, path, _, _ in calls)


def test_index_reuses_completed_files_after_failed_split_request(monkeypatch, ollama, tmp_path):
    monkeypatch.setattr(semantic, "FILES_PER_CHECKPOINT", 2)
    request = embedding._ollama_json
    document_calls = []
    fail_second_half = True

    def constrained_ollama(method, path, body=None, **kwargs):
        if path == "/api/embed" and all("\n" in text for text in body["input"]):
            paths = tuple(text.split("\n", 1)[0] for text in body["input"])
            document_calls.append(paths)
            if paths == ("03.ts", "04.ts") or (fail_second_half and paths == ("04.ts",)):
                raise provider.ProviderError("ollama_unavailable", "timed out")
        return request(method, path, body, **kwargs)

    monkeypatch.setattr(embedding, "_ollama_json", constrained_ollama)
    database = tmp_path / "project.sqlite3"
    store = Store(database)
    files = {f"{number:02}.ts": f"export const item{number} = {number};\n" for number in range(1, 5)}
    store.stage("capture", files, [], Event())
    store.publish("capture", WikiBuild([], [], [], {}), Event())

    def resolve(model):
        return embedding.discover_embedder(model or GENERIC)

    assert not semantic.SemanticIndex(store, resolve).build("capture", Event())
    assert document_calls == [("01.ts", "02.ts"), ("03.ts", "04.ts"), ("03.ts",), ("04.ts",)]
    assert semantic.SemanticIndex(store, resolve).search_code("capture", "which files are interesting?") == []
    with store._connection() as connection:
        assert [row["path"] for row in connection.execute("SELECT path FROM semantic_files ORDER BY path")] == ["01.ts", "02.ts"]
        assert connection.execute("SELECT COUNT(*) FROM semantic_passages").fetchone()[0] == 2

    fail_second_half = False
    document_calls.clear()
    reopened = semantic.SemanticIndex(Store(database), resolve)
    assert reopened.build("capture", Event())
    assert document_calls == [("03.ts", "04.ts"), ("03.ts",), ("04.ts",)]
    results = reopened.search_code("capture", "which files are interesting?")
    assert {result["path"]: result["text"] for result in results} == {
        path: text.rstrip("\n") for path, text in files.items()
    }


def test_wiki_cues_find_cited_original_code_only_in_the_published_snapshot(monkeypatch, ollama, tmp_path):
    models, _, calls = ollama
    question = "没发成功的通知怎么过会儿自己重来？"
    title = "失败消息的延迟重派"
    request = embedding._ollama_json
    store = Store(tmp_path / "project.sqlite3")

    def indexed_ideas(method, endpoint, body=None, **kwargs):
        if endpoint == "/api/embed":
            calls.append((method, endpoint, body, kwargs))
            return {"embeddings": [
                [1, 0, 0] if text == question or text.startswith(title) else [0, 1, 0]
                for text in body["input"]
            ]}
        return request(method, endpoint, body, **kwargs)

    def resolve(model):
        return embedding.discover_embedder(model or GENERIC)

    monkeypatch.setattr(embedding, "_ollama_json", indexed_ideas)
    index = semantic.SemanticIndex(store, resolve)
    path = "src/delivery/backoff.ts"
    implementation = "export function onFailure(message) { scheduleRetry(message); }"
    source_lines = [f"// Queue helper {number}" for number in range(1, 81)]
    source_lines[71] = implementation
    before = "\n".join(source_lines) + "\n"
    after = before.replace(implementation, "export function abandonTerminal(message) { drop(message); }")
    pages = [{
        "page_id": "redelivery", "title": title, "summary": "处理未成功发送的任务",
        "sections": [{
            "heading": "处理暂时无法送达的消息", "body": "任务被下游拒绝后先暂存，等到延时结束再放回队列。",
            "evidence": [{"path": path, "start_line": 72, "end_line": 72}],
        }],
    }]
    store.stage("before", {path: before}, [], Event())
    assert index.build("before", Event())
    index.index_wiki("before", pages, Event())
    with pytest.raises(LookupError):
        index.search_code("before", question)
    store.publish("before", WikiBuild(pages, [], [], {}), Event())

    store.stage("after", {path: after}, [], Event())
    assert index.build("after", Event())
    store.publish("after", WikiBuild([], [], [], {}), Event())
    assert index.search_code("after", question) == []
    hit, = index.search_code("before", question)
    assert hit["match_type"] == "semantic"
    assert (hit["snapshot_id"], hit["path"]) == ("before", path)
    assert hit["start_line"] <= 72 <= hit["end_line"]
    assert hit["text"] == "\n".join(source_lines[hit["start_line"] - 1:hit["end_line"]])
    assert implementation in hit["text"]
    assert hit["url"] == f"/?snapshot_id=before&path=src%2Fdelivery%2Fbackoff.ts#L{hit['start_line']}"

    del models[GENERIC]
    calls.clear()
    assert index.search_code("before", question) == []
    exact = index.search_code("after", "abandonTerminal")
    assert exact == store.search_code("after", "abandonTerminal")
    assert exact[0]["path"] == path
    assert all(endpoint != "/api/embed" for _, endpoint, _, _ in calls)
