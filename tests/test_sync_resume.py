import json
from threading import Event
from unittest.mock import Mock

import pytest

from deepwiki import wiki
from deepwiki.project import LLMSettings, MachineSettings, Project
from deepwiki.provider import ProviderError
from deepwiki.semantic import SemanticIndex
from deepwiki.storage import StorageError, Store
from deepwiki.sync import Sync
from deepwiki.wiki import WikiBuild
from deepwiki.wiki_coverage import Topic


SOURCES = {
    "src/main.py": "def run():\n    return load_records()\n",
    "src/data.py": "def load_records():\n    return repository.read()\n",
}
PAGE_IDS = ["overview", "architecture"]


class Embedder:
    name = "test-embed:latest"
    digest = "a" * 64
    dimensions = 3

    def embed(self, texts, *, query=False):
        return [(1.0, 0.0, 0.0) for _ in texts]


class Model:
    def __init__(self, *, fail_page=None):
        self.fail_page = fail_page
        self.calls = []

    def generate(self, prompt, schema, *, cancel=None):
        request = json.loads(prompt)
        self.calls.append(request)
        if request["task"] == "plan_wiki_topics":
            return {"topics": [
                {"page_id": topic["page_id"], "title": topic["title"], "question": "How are records loaded?"}
                for topic in request["topics"]
            ]}
        if request["task"] == "plan_wiki":
            return {"pages": [
                {"page_id": page_id, "title": page_id.title(), "question": "How are records loaded?",
                 "summary": "The record loading implementation.", "source_paths": list(SOURCES), "related_page_ids": []}
                for page_id in PAGE_IDS
            ], "glossary": []}
        page_id = request["page"]["page_id"]
        if page_id == self.fail_page:
            raise ProviderError("context_exceeded", "Ollama context length exceeded")
        result = {
            "page_id": page_id, "summary": "The entry reads records through the repository.",
            "sections": [
                {"heading": f"Implementation {index}", "body": "The entry calls the record loader.",
                 "evidence_ids": [snippet["id"]]}
                for index, snippet in enumerate(request["evidence"])
            ],
            "related_page_ids": [],
        }
        if request["task"] == "write_wiki_topic":
            result["flow"] = []
        return result


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    for path, text in SOURCES.items():
        target = root / path
        target.parent.mkdir(exist_ok=True)
        target.write_text(text)
    return Project.open(root, initialize=True, data_root=tmp_path / "machine")


@pytest.mark.parametrize("mode", ["detailed", "legacy"])
def test_context_pause_survives_restart_and_reuses_frozen_index_plan_and_pages(project, monkeypatch, mode):
    topics = [
        Topic(page_id, "project", "Project", page_id.title(), "How are records loaded?",
              "overview" if page_id == "overview" else "architecture", tuple(SOURCES), tuple(SOURCES))
        for page_id in PAGE_IDS
    ] if mode == "detailed" else []
    monkeypatch.setattr(wiki, "discover_topics", lambda *_: topics)
    store = Store(project.database)
    store.stage("previous", {"previous.py": "old = True"}, [], Event())
    store.publish("previous", WikiBuild([], [], [], {}), Event())
    semantic = SemanticIndex(store, lambda _: Embedder())
    model = Model(fail_page="architecture")
    old_settings = LLMSettings("ollama", "old:latest")
    MachineSettings(planning=old_settings, writing=old_settings).save(project.data_root)
    sync = Sync(project, store, lambda *_, **__: model, semantic=semantic)
    snapshot_id = sync.start()["snapshot_id"]
    paused = sync.wait(5)
    assert paused["state"] == "paused", paused
    assert paused["stage"] == "writing"
    assert paused["resumable"] and paused["indexed"]
    assert paused["saved_pages"] == 1
    assert store.published()["snapshot_id"] == "previous"
    with store._connection() as connection:
        assert connection.execute("SELECT COUNT(*) FROM semantic_files").fetchone()[0] == len(SOURCES)

    # A running checkpoint also recovers after an abrupt process exit.
    _, checkpoint = store.pending_sync()
    checkpoint["status"]["state"] = "running"
    store.save_sync_checkpoint(snapshot_id, checkpoint)
    (project.root / "src/main.py").write_text("NEW WORKSPACE CONTENTS\n")
    (project.root / ".deepwiki.toml").write_text("invalid = [toml")
    new_settings = LLMSettings("ollama", "larger:latest", "none")
    MachineSettings(planning=new_settings, writing=new_settings).save(project.data_root)
    restored_store = Store(project.database)
    restored_semantic = SemanticIndex(restored_store, lambda _: Embedder())
    restored_semantic.build = Mock(side_effect=AssertionError("Completed semantic index was rebuilt"))
    resumed_model = Model()
    configured = []

    def make_provider(_path, name, _run_root, *, provider, effort):
        configured.append((name, provider, effort))
        return resumed_model

    resumed = Sync(project, restored_store, make_provider, semantic=restored_semantic)
    assert resumed.status()["state"] == "paused"
    assert resumed.status()["saved_pages"] == 1
    assert resumed.resume()["snapshot_id"] == snapshot_id
    finished = resumed.wait(5)
    assert finished["state"] == "succeeded", finished
    assert not finished["resumable"]
    assert configured == [("larger:latest", "ollama", "none")] * 2
    assert [call["page"]["page_id"] for call in resumed_model.calls] == ["architecture"]
    restored_semantic.build.assert_not_called()
    assert restored_store.read_source(snapshot_id, "src/main.py")["text"] == SOURCES["src/main.py"]
    assert restored_store.pending_sync() is None
    assert restored_store.published()["page_count"] == 2
    with pytest.raises(RuntimeError, match="没有可继续"):
        resumed.resume()


def test_index_only_works_without_wiki_settings_and_survives_restart(project):
    store = Store(project.database)
    semantic = SemanticIndex(store, lambda _: Embedder())
    factory = Mock(side_effect=AssertionError("Indexing invoked a Wiki model"))
    sync = Sync(project, store, factory, semantic=semantic)
    snapshot_id = sync.start(index_only=True)["snapshot_id"]
    paused = sync.wait(5)
    assert paused["state"] == "paused", paused
    assert paused["indexed"] and paused["resumable"]
    assert paused["error"] is None
    factory.assert_not_called()
    reopened = Sync(project, Store(project.database), factory, semantic=semantic)
    assert reopened.status()["snapshot_id"] == snapshot_id
    assert reopened.status()["indexed"]
    assert store.published() is None


def test_checkpoint_is_not_expired_and_explicit_fresh_capture_replaces_it(project):
    store = Store(project.database)
    cancel = Event()
    store.stage("draft", SOURCES, [], cancel, checkpoint={"progress": "saved"})
    with store._connection() as connection:
        connection.execute("UPDATE snapshots SET captured_at = '2000-01-01' WHERE snapshot_id = 'draft'")
    store.stage("unrelated", {"temporary.py": "temporary = True"}, [], cancel)
    assert store.staged_sources("draft") == SOURCES
    assert store.pending_sync() == ("draft", {"progress": "saved"})
    store.stage("fresh", {"new.py": "new = True"}, [], cancel, checkpoint={"progress": "new"})
    assert store.pending_sync() == ("fresh", {"progress": "new"})
    with pytest.raises(StorageError):
        store.staged_sources("draft")


def test_failed_fresh_scan_keeps_previous_draft_resumable_without_restart(project, monkeypatch):
    monkeypatch.setattr(wiki, "discover_topics", lambda *_: [])
    store = Store(project.database)
    sync = Sync(project, store, lambda *_, **__: Model(), semantic=SemanticIndex(store, lambda _: Embedder()))
    snapshot_id = sync.start(index_only=True)["snapshot_id"]
    assert sync.wait(5)["state"] == "paused"
    (project.root / ".deepwiki.toml").write_text("invalid = [toml")
    sync.start()
    failed = sync.wait(5)
    assert failed["state"] == "failed"
    assert failed["resumable"] and failed["indexed"]
    assert sync.resume()["snapshot_id"] == snapshot_id
    assert sync.wait(5)["state"] == "succeeded"


def test_cancelled_page_can_resume_and_duplicate_start_is_rejected(project, monkeypatch):
    monkeypatch.setattr(wiki, "discover_topics", lambda *_: [])
    store = Store(project.database)
    entered = Event()

    class PausingModel(Model):
        def generate(self, prompt, schema, *, cancel=None):
            task = json.loads(prompt)
            if task.get("page", {}).get("page_id") == "architecture":
                entered.set()
                assert cancel.wait(5)
                raise ProviderError("cancelled", "Paused")
            return super().generate(prompt, schema, cancel=cancel)

    model = PausingModel()
    sync = Sync(project, store, lambda *_, **__: model)
    snapshot_id = sync.start()["snapshot_id"]
    assert entered.wait(5)
    with pytest.raises(RuntimeError, match="进行"):
        sync.resume()
    assert sync.cancel()
    assert sync.wait(5)["saved_pages"] == 1
    resumed_model = Model()
    resumed = Sync(project, store, lambda *_, **__: resumed_model)
    assert resumed.status()["state"] == "cancelled"
    resumed.resume()
    assert resumed.wait(5)["state"] == "succeeded"
    assert [call["page"]["page_id"] for call in resumed_model.calls] == ["architecture"]
    assert store.published()["snapshot_id"] == snapshot_id


def test_final_checkpoint_finishes_before_another_task_or_shutdown(project, monkeypatch):
    monkeypatch.setattr(wiki, "discover_topics", lambda *_: [])
    store = Store(project.database)
    save = store.save_sync_checkpoint
    entered = Event()
    release = Event()

    def block_final_save(snapshot_id, checkpoint):
        if checkpoint["status"]["state"] == "paused":
            entered.set()
            assert release.wait(5)
        save(snapshot_id, checkpoint)

    monkeypatch.setattr(store, "save_sync_checkpoint", block_final_save)
    sync = Sync(project, store, lambda *_, **__: Model())
    sync.start(index_only=True)
    try:
        assert entered.wait(5)
        assert sync.status()["state"] == "paused"
        with pytest.raises(RuntimeError, match="进行"):
            sync.start()
        with pytest.raises(RuntimeError, match="进行"):
            sync.resume()
        assert not sync.prepare_shutdown()
    finally:
        release.set()
    assert sync.wait(5)["state"] == "paused"
    sync.resume()
    assert sync.wait(5)["state"] == "succeeded"
