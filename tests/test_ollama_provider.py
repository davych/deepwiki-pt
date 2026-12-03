import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread, Timer
from time import monotonic

import pytest

from deepwiki import provider as providers
from deepwiki.project import LLMSettings, MachineSettings, Project
from deepwiki.provider import CodexProvider, ProviderError
from deepwiki.storage import Store
from deepwiki.sync import Sync


RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}
PRIVATE_SOURCE = "private repository contents"
PRIVATE_UPSTREAM = "private upstream response contents"


class LocalOllama:
    def __init__(self):
        self.requests = []
        self.models = [{"name": "local:latest"}]
        self.metadata = {"thinking": {"values": [False, True, "low", "high"]}}
        self.response = {"done": True, "message": {"content": '{"answer":"DeepWiki"}'}}
        self.status = 200
        self.entered = Event()
        self.release = Event()
        self.release.set()
        self.answer = None


@pytest.fixture
def local_ollama(monkeypatch):
    local = LocalOllama()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            local.requests.append((self.command, self.path, None))
            assert self.path == "/api/tags"
            self.respond(200, {"models": local.models})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            local.requests.append((self.command, self.path, body))
            if self.path == "/api/show":
                self.respond(200, local.metadata)
                return
            assert self.path == "/api/chat"
            local.entered.set()
            if not local.release.wait(5):
                return
            response = local.answer(body) if local.answer else local.response
            self.respond(local.status, response)

        def respond(self, status, body):
            encoded = json.dumps(body).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    worker.start()
    monkeypatch.setattr(providers, "OLLAMA_PORT", server.server_port)
    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:1234")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:1234")
    monkeypatch.setenv("OLLAMA_HOST", "https://remote.invalid")
    monkeypatch.setenv("CODEX_OSS_BASE_URL", "https://remote.invalid/v1")

    def reject_cli(*_args, **_kwargs):
        pytest.fail("An Ollama operation attempted to find or launch a CLI")

    monkeypatch.setattr(providers.shutil, "which", reject_cli)
    monkeypatch.setattr(providers.subprocess, "Popen", reject_cli)
    try:
        yield local
    finally:
        local.release.set()
        server.shutdown()
        server.server_close()
        worker.join(2)


@pytest.mark.parametrize("codex_path", [None, "/missing/codex", "not-an-absolute-path"])
def test_local_generation_and_probe_work_without_codex(local_ollama, tmp_path, codex_path, caplog):
    provider = CodexProvider(codex_path, "local", tmp_path / "runs", provider="ollama")
    with caplog.at_level(logging.INFO, logger=providers.__name__):
        assert provider.generate(PRIVATE_SOURCE, RESPONSE_SCHEMA) == {"answer": "DeepWiki"}
        probe = provider.probe()
    assert probe["available"] is True
    assert probe["model"] == "local:latest"
    assert not probe.get("codex_path")
    chats = [body for _, path, body in local_ollama.requests if path == "/api/chat"]
    assert len(chats) == 2
    assert chats[0]["model"] == "local:latest"
    assert chats[0]["stream"] is False
    assert chats[0]["format"] == RESPONSE_SCHEMA
    assert json.dumps(RESPONSE_SCHEMA, separators=(",", ":")) in chats[0]["messages"][0]["content"]
    assert chats[0]["options"]["temperature"] == 0
    assert chats[0]["messages"][-1] == {"role": "user", "content": PRIVATE_SOURCE}
    assert "think" not in chats[0]
    assert PRIVATE_SOURCE not in caplog.text
    assert not provider.run_root.exists()


@pytest.mark.parametrize(("effort", "think"), [("none", False), ("on", True), ("low", "low"), ("high", "high")])
def test_local_generation_passes_native_thinking_controls(local_ollama, tmp_path, effort, think):
    provider = CodexProvider("/missing/codex", "local", tmp_path, provider="ollama", effort=effort)
    assert provider.generate(PRIVATE_SOURCE, RESPONSE_SCHEMA) == {"answer": "DeepWiki"}
    request = next(body for _, path, body in local_ollama.requests if path == "/api/chat")
    assert request["think"] == think
    assert type(request["think"]) is type(think)


@pytest.mark.parametrize(("content", "category"), [
    ('{"answer":', "invalid_json"),
    ('{"answer":42}', "schema_mismatch"),
    ('{"answer":"one","answer":"two"}', "invalid_json"),
    ('{"answer":NaN}', "invalid_json"),
])
def test_local_output_is_validated_without_exposing_payload(local_ollama, tmp_path, content, category, caplog):
    local_ollama.response["message"]["content"] = content
    provider = CodexProvider("/missing/codex", "local", tmp_path, provider="ollama")
    with pytest.raises(ProviderError) as caught:
        provider.generate(PRIVATE_SOURCE, RESPONSE_SCHEMA)
    assert caught.value.category == category
    assert "Codex" not in str(caught.value)
    assert PRIVATE_SOURCE not in str(caught.value) + str(caught.value.details) + caplog.text


@pytest.mark.parametrize(("status", "response"), [
    (500, {"error": PRIVATE_UPSTREAM}),
    (200, {"error": PRIVATE_UPSTREAM}),
    (200, {"done": False, "message": {"content": '{"answer":"DeepWiki"}'}}),
    (200, {"done": True, "message": {"content": None}}),
    (200, {"done": True, "message": {"content": '{"answer":"DeepWiki"}', "tool_calls": [{"function": {"name": "shell"}}]}}),
])
def test_local_service_failures_are_reported_as_local_errors(local_ollama, tmp_path, status, response, caplog):
    local_ollama.status = status
    local_ollama.response = response
    provider = CodexProvider("/missing/codex", "local", tmp_path, provider="ollama")
    with pytest.raises(ProviderError) as caught:
        provider.generate(PRIVATE_SOURCE, RESPONSE_SCHEMA)
    diagnostic = str(caught.value) + str(caught.value.details) + caplog.text
    assert "Codex" not in str(caught.value)
    assert PRIVATE_SOURCE not in diagnostic
    assert PRIVATE_UPSTREAM not in diagnostic


def test_local_generation_length_limit_is_reported_as_context_exceeded(local_ollama, tmp_path):
    local_ollama.response["done_reason"] = "length"
    provider = CodexProvider("/missing/codex", "local", tmp_path, provider="ollama")
    with pytest.raises(ProviderError) as caught:
        provider.generate(PRIVATE_SOURCE, RESPONSE_SCHEMA)
    assert caught.value.category == "context_exceeded"
    assert "Codex" not in str(caught.value)


def test_local_generation_timeout_closes_a_stalled_request(local_ollama, tmp_path, monkeypatch):
    local_ollama.release.clear()
    monkeypatch.setattr(providers, "GENERATION_TIMEOUT", 0.15)
    provider = CodexProvider("/missing/codex", "local", tmp_path, provider="ollama")
    started = monotonic()
    with pytest.raises(ProviderError) as caught:
        provider.generate(PRIVATE_SOURCE, RESPONSE_SCHEMA)
    assert local_ollama.entered.is_set()
    assert caught.value.category == "timeout"
    assert "Codex" not in str(caught.value)
    assert monotonic() - started < 2


def test_local_generation_cancels_a_stalled_request(local_ollama, tmp_path):
    local_ollama.release.clear()
    cancel = Event()

    def cancel_when_requested():
        if local_ollama.entered.wait(2):
            cancel.set()

    timer = Timer(0, cancel_when_requested)
    timer.start()
    provider = CodexProvider("/missing/codex", "local", tmp_path, provider="ollama")
    started = monotonic()
    try:
        with pytest.raises(ProviderError) as caught:
            provider.generate(PRIVATE_SOURCE, RESPONSE_SCHEMA, cancel=cancel)
        assert caught.value.category == "cancelled"
        assert "Codex" not in str(caught.value)
        assert monotonic() - started < 2
    finally:
        local_ollama.release.set()
        timer.join(2)


@pytest.mark.parametrize("cloud_metadata", ["tag", "listing", "details"])
def test_local_generation_never_sends_source_to_a_cloud_model(local_ollama, tmp_path, cloud_metadata):
    model = "local"
    if cloud_metadata == "tag":
        model = "local:cloud"
    elif cloud_metadata == "listing":
        local_ollama.models[0]["remote_host"] = "https://remote.invalid"
    else:
        local_ollama.metadata["remote_model"] = "remote-model"
    provider = CodexProvider("/missing/codex", model, tmp_path, provider="ollama")
    with pytest.raises(ProviderError) as caught:
        provider.generate(PRIVATE_SOURCE, RESPONSE_SCHEMA)
    assert caught.value.category == "cloud_model"
    assert all(path != "/api/chat" for _, path, _ in local_ollama.requests)


@pytest.mark.parametrize(("model", "effort", "category"), [
    ("missing-model", "default", "model_missing"),
    ("local", "max", "effort_selection"),
])
def test_local_configuration_errors_stop_before_generation(local_ollama, tmp_path, model, effort, category):
    provider = CodexProvider("/missing/codex", model, tmp_path, provider="ollama", effort=effort)
    with pytest.raises(ProviderError) as caught:
        provider.generate(PRIVATE_SOURCE, RESPONSE_SCHEMA)
    assert caught.value.category == category
    assert all(path != "/api/chat" for _, path, _ in local_ollama.requests)


def test_local_generation_rejects_an_invalid_output_schema(local_ollama, tmp_path):
    provider = CodexProvider("/missing/codex", "local", tmp_path, provider="ollama")
    with pytest.raises(ProviderError) as caught:
        provider.generate(PRIVATE_SOURCE, {"type": "invalid"})
    assert caught.value.category == "invalid_schema"
    assert all(path != "/api/chat" for _, path, _ in local_ollama.requests)


def test_sync_plans_writes_and_publishes_using_only_ollama(local_ollama, tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    project = Project.open(root, initialize=True, data_root=tmp_path / "machine")
    (root / ".deepwiki.toml").write_text("[scan]\nrespect_gitignore = false\n")
    (root / "orders").mkdir()
    (root / "orders" / "cancel.ts").write_text("export const cancelled = true;\n")
    local = LLMSettings("ollama", "local:latest")
    MachineSettings("/missing/codex", local, local).save(project.data_root)
    tasks = []

    def answer(request):
        task = json.loads(request["messages"][-1]["content"])
        tasks.append(task["task"])
        if task["task"] == "plan_wiki":
            result = {
                "pages": [{
                    "page_id": "current-flow", "title": "Current flow", "summary": "Find cancellation.",
                    "question": "How are orders cancelled?", "source_paths": ["orders/cancel.ts"],
                    "related_page_ids": [],
                }],
                "glossary": [],
            }
        else:
            result = {
                "page_id": task["page"]["page_id"], "summary": "The module exports cancellation state.",
                "sections": [{
                    "heading": "Cancellation", "body": "The module exports cancelled as true.",
                    "evidence_ids": [task["evidence"][0]["id"]],
                }],
                "related_page_ids": [],
            }
        return {"done": True, "message": {"content": json.dumps(result)}}

    local_ollama.answer = answer
    store = Store(project.database)
    sync = Sync(project, store)
    snapshot_id = sync.start()["snapshot_id"]
    status = sync.wait(5)
    assert status["state"] == "succeeded", status
    assert tasks == ["plan_wiki", "write_wiki_page"]
    assert store.published()["snapshot_id"] == snapshot_id
    page = store.read_page(snapshot_id, "current-flow")
    assert page["sections"][0]["evidence"][0]["path"] == "orders/cancel.ts"
    assert not project.run_root.exists()
