import json
import subprocess
from dataclasses import replace
from pathlib import Path
from threading import Event
from urllib.parse import parse_qs, urlsplit

import pytest

from deepwiki import scan
from deepwiki.project import CONFIG_NAME, LLMSettings, MachineSettings, Project
from deepwiki.provider import ProviderError
from deepwiki.scan import ScanError, capture_project
from deepwiki.storage import StorageError, Store
from deepwiki.sync import Sync
from deepwiki.wiki import WikiBuild


@pytest.fixture
def project(tmp_path: Path) -> Project:
    root = tmp_path / "project"
    root.mkdir()
    return Project.open(root, initialize=True, data_root=tmp_path / "machine")


def test_init_preserves_config_and_isolates_projects(project: Project) -> None:
    config = project.root / CONFIG_NAME
    assert "[wiki.flows]" in config.read_text()
    contents = b'[wiki]\nentry_files = ["src/main.ts"]\n[wiki.modules]\nMain = ["src"]\n'
    config.write_bytes(contents)
    again = Project.open(project.root, initialize=True, data_root=project.data_root)
    assert config.read_bytes() == contents
    assert again == project
    assert again.load_config().entry_files == ("src/main.ts",)
    assert again.load_config().modules == {"Main": ("src",)}

    other_root = project.root.with_name("other")
    other_root.mkdir()
    other = Project.open(other_root, initialize=True, data_root=project.data_root)
    assert other.port != project.port
    assert project.database == project.root / "deepwiki.sqlite3"
    assert other.database == other.root / "deepwiki.sqlite3"
    assert project.legacy_database == project.data_dir / "deepwiki.sqlite3"

    local_model = LLMSettings("ollama", "local:latest")
    settings = MachineSettings("/opt/local/bin/codex", local_model, local_model)
    settings.save(project.data_root)
    assert MachineSettings.load(other.data_root) == settings
    store = Store(project.database)
    store.set_mcp_enabled(True)
    assert Store(again.database).mcp_enabled()
    assert not Store(other.database).mcp_enabled()


def test_capture_respects_git_ignore_but_keeps_tracked_and_new_sources(project: Project) -> None:
    try:
        subprocess.run(["git", "init", "-q", str(project.root)], check=True)
    except FileNotFoundError:
        pytest.skip("Git is unavailable")
    (project.root / ".gitignore").write_text("scratch/\n*.generated.ts\n")
    (project.root / "scratch").mkdir()
    (project.root / "scratch" / "transcript.json").write_text("{}")
    (project.root / "tracked.generated.ts").write_text("export const tracked = true;")
    (project.root / "new.ts").write_text("export const untracked = true;")
    subprocess.run(["git", "add", "-f", "tracked.generated.ts"], cwd=project.root, check=True)

    config = project.load_config()
    captured = capture_project(project.root, config, Event())
    assert set(captured.files) == {"tracked.generated.ts", "new.ts"}
    assert any(skip["path"] == "scratch" and "Git" in skip["detail"] for skip in captured.skipped)

    unfiltered = capture_project(project.root, replace(config, respect_gitignore=False), Event())
    assert "scratch/transcript.json" in unfiltered.files


def test_capture_excludes_generated_databases_even_with_broad_includes(project: Project) -> None:
    artifacts = {
        "deepwiki.sqlite3", "deepwiki.sqlite3-wal", "deepwiki.sqlite3-shm", "deepwiki.sqlite3-journal",
        ".deepwiki-db-candidate", ".deepwiki-db-candidate-journal",
    }
    for artifact in artifacts:
        (project.root / artifact).write_text("generated")
    (project.root / "main.ts").write_text("source")

    config = replace(project.load_config(), include=("*",), exclude=(), respect_gitignore=False)
    captured = capture_project(project.root, config, Event())

    assert captured.files == {"main.ts": "source"}
    assert {item["path"] for item in captured.skipped if item["reason"] == "rule"} >= artifacts


def test_capture_filters_private_files_reports_skips_and_preserves_text(
    project: Project, monkeypatch: pytest.MonkeyPatch,
) -> None:
    (project.root / ".env.local").write_text("PRIVATE")
    (project.root / "credentials.json").write_text("PRIVATE")
    (project.root / "dist").mkdir()
    (project.root / "dist" / "build.ts").write_text("artifact")
    outside = project.root.with_name("outside")
    outside.mkdir()
    (outside / "secret.ts").write_text("secret")
    (project.root / "alias").symlink_to(outside, target_is_directory=True)
    (project.root / "alias.ts").symlink_to(outside / "secret.ts")
    (project.root / "readme.md").write_bytes(b"one\r\ntwo\n")
    (project.root / "huge.md").write_bytes(b" " * 15)
    (project.root / "binary.ts").write_bytes(b"\0\1")
    (project.root / "ignored.xyz").touch()
    (project.root / "unreadable.ts").touch()
    open_file = scan.os.open

    def deny_one_read(path, *args, **kwargs):
        if path == "unreadable.ts":
            raise PermissionError
        return open_file(path, *args, **kwargs)

    monkeypatch.setattr(scan.os, "open", deny_one_read)
    config = replace(project.load_config(), max_file_bytes=10)
    captured = capture_project(project.root, config, Event())
    assert captured.files == {"readme.md": "one\r\ntwo\n"}
    skipped = {item["path"]: item["reason"] for item in captured.skipped}
    assert skipped == {
        ".deepwiki.toml": "rule",
        ".env.local": "rule",
        "alias": "rule",
        "alias.ts": "rule",
        "binary.ts": "encoding",
        "credentials.json": "rule",
        "dist": "rule",
        "huge.md": "size",
        "ignored.xyz": "rule",
        "unreadable.ts": "read_error",
    }


@pytest.mark.parametrize("keep_editing", [False, True])
def test_capture_retries_one_unstable_inventory(
    project: Project, monkeypatch: pytest.MonkeyPatch, keep_editing: bool,
) -> None:
    source = project.root / "main.ts"
    source.write_text("first")
    traverse = scan._traverse
    captures = 0

    def continue_editing(*args, capture, **kwargs):
        nonlocal captures
        result = traverse(*args, capture=capture, **kwargs)
        if capture:
            captures += 1
            if captures == 1 or keep_editing:
                source.write_text("changed" * captures)
        return result

    monkeypatch.setattr(scan, "_traverse", continue_editing)
    if keep_editing:
        with pytest.raises(ScanError) as error:
            capture_project(project.root, project.load_config(), Event())
        assert error.value.category == "changing_files"
    else:
        result = capture_project(project.root, project.load_config(), Event())
        assert result.files == {"main.ts": "changed"}
    assert captures == 2


def test_store_publishes_index_source_and_pages_together(project: Project) -> None:
    store = Store(project.database)
    cancel = Event()
    files = {"src/some & file.ts": "line 1\nexport const Order = 1;\n", "tools/unreferenced.py": "magic_story = True"}
    page = {
        "page_id": "entry",
        "title": "Entry",
        "summary": "Find the main module.",
        "related_page_ids": [],
        "sections": [{
            "heading": "Implementation",
            "body": "The main module defines Order.",
            "evidence": [{"path": "src/some & file.ts", "start_line": 2, "end_line": 2}],
        }],
    }
    build = WikiBuild([page], [], [], {"src/some & file.ts": [("Order", 2)]})

    store.stage("first", files, [], cancel)
    assert store.list_pages() == {"snapshot_id": None, "pages": []}
    with pytest.raises(LookupError):
        store.read_source("first", "src/some & file.ts")
    with pytest.raises(LookupError):
        store.search_code("first", "Order")
    store.publish("first", build, cancel)
    citation = store.read_page("first", "entry")["sections"][0]["evidence"][0]
    assert parse_qs(urlsplit(citation["url"]).query) == {
        "snapshot_id": ["first"], "path": ["src/some & file.ts"],
    }
    assert urlsplit(citation["url"]).fragment == "L2"
    assert store.search_code("first", "Order")[0]["match_line"] == 2
    assert store.search_code("first", "some & file.ts")[0]["path"] == "src/some & file.ts"
    assert store.search_code("first", "magic_story")[0]["path"] == "tools/unreferenced.py"
    assert store.search_code("first", " 1")[0]["match_line"] == 1
    assert store.search_code("first", 'literal"x') == []

    store.stage("bad", {"other.md": "# Different"}, [], cancel)
    invalid = WikiBuild([], [], [("other.md", "missing.ts")], {})
    with pytest.raises(StorageError):
        store.publish("bad", invalid, cancel)
    assert store.list_pages()["snapshot_id"] == "first"
    assert store.read_source("first", "src/some & file.ts")["text"] == files["src/some & file.ts"]
    with pytest.raises(LookupError):
        store.read_source("bad", "other.md")
    store.discard("bad")


class ScriptedProvider:
    def __init__(self, defect: str | None = None) -> None:
        self.defect = defect
        self.tasks: list[str] = []
        self.started = Event()
        self.resume = Event()

    def generate(self, prompt: str, schema: dict, *, cancel: Event | None = None) -> dict:
        task = json.loads(prompt)
        self.tasks.append(task["task"])
        if task["task"] == "plan_wiki":
            self.started.set()
            if self.defect == "pause":
                assert self.resume.wait(5)
            if self.defect == "cancel":
                assert cancel is not None and cancel.wait(5)
                raise ProviderError("cancelled", "Cancelled")
            return {
                "pages": [{
                    "page_id": "current-flow",
                    "title": "Current flow",
                    "summary": "Find the order workflow in the source.",
                    "question": "How does the order flow run?",
                    "source_paths": ["orders/cancel.ts"],
                    "related_page_ids": [],
                }],
                "glossary": [],
            }
        return {
            "page_id": task["page"]["page_id"],
            "summary": "Cancelling an order publishes its cancellation event.",
            "sections": [{
                "heading": "Cancellation",
                "body": "The cancellation module publishes an order event.",
                "evidence_ids": ["E999"] if self.defect == "bad_reference" else [task["evidence"][0]["id"]],
            }],
            "related_page_ids": [],
        }


def test_sync_rebuilds_snapshot_after_add_modify_delete_and_keeps_prior_publication(project: Project) -> None:
    store = Store(project.database)
    orders = project.root / "orders"
    orders.mkdir()
    source = orders / "cancel.ts"
    source.write_text("export const oldOrderEvent = 1;")
    (project.root / "delete-me.md").write_text("Historical documentation")
    provider = ScriptedProvider()
    sync = Sync(project, store, lambda *_, **__: provider)

    first = sync.start()["snapshot_id"]
    assert sync.wait(5)["state"] == "succeeded"
    assert store.published()["snapshot_id"] == first
    assert store.read_page(first, "current-flow")["sections"][0]["evidence"][0]["path"] == "orders/cancel.ts"

    source.write_text("export const newOrderEvent = 2;")
    (project.root / "delete-me.md").unlink()
    (project.root / "new-file.py").write_text("needle_for_all_source_search = 1")
    provider = ScriptedProvider("pause")
    second = sync.start()["snapshot_id"]
    try:
        assert provider.started.wait(5)
        assert sync.status()["stage"] == "planning"
        assert store.published()["snapshot_id"] == first
        with pytest.raises(LookupError):
            store.read_source(second, "orders/cancel.ts")
        with pytest.raises(RuntimeError):
            sync.start()
        source.write_text("export const afterFreeze = 3;")
    finally:
        provider.resume.set()
    assert sync.wait(5)["state"] == "succeeded"
    assert store.published()["snapshot_id"] == second
    assert "newOrderEvent" in store.read_source(second, "orders/cancel.ts")["text"]
    assert "oldOrderEvent" in store.read_source(first, "orders/cancel.ts")["text"]
    with pytest.raises(LookupError):
        store.read_source(second, "delete-me.md")
    assert store.read_source(first, "delete-me.md")["text"] == "Historical documentation"
    assert store.search_code(second, "needle_for_all_source_search")[0]["path"] == "new-file.py"

    provider = ScriptedProvider("bad_reference")
    failed = sync.start()["snapshot_id"]
    status = sync.wait(5)
    assert status["state"] == "failed"
    assert status["error_category"] == "wiki_reference"
    assert store.published()["snapshot_id"] == second
    with pytest.raises(LookupError):
        store.read_source(failed, "orders/cancel.ts")


def test_sync_uses_the_saved_provider_for_each_stage(project: Project) -> None:
    store = Store(project.database)
    orders = project.root / "orders"
    orders.mkdir()
    (orders / "cancel.ts").write_text("export const cancelled = true;")
    codex_path = "/opt/local/bin/codex"
    planning = LLMSettings("codex", "cloud-model", "high")
    writing = LLMSettings("ollama", "local:latest")
    MachineSettings(codex_path, planning, writing).save(project.data_root)

    configured_providers = {}

    def make_provider(path, model, run_root, *, provider, effort):
        assert path == codex_path
        assert run_root == project.run_root
        scripted = ScriptedProvider()
        configured_providers[provider, model, effort] = scripted
        return scripted

    sync = Sync(project, store, make_provider)
    snapshot = sync.start()["snapshot_id"]
    status = sync.wait(5)
    assert status["state"] == "succeeded", status
    assert {settings: provider.tasks for settings, provider in configured_providers.items()} == {
        ("codex", "cloud-model", "high"): ["plan_wiki"],
        ("ollama", "local:latest", "default"): ["write_wiki_page"],
    }
    assert store.published()["snapshot_id"] == snapshot


def test_sync_cancellation_does_not_publish(project: Project) -> None:
    store = Store(project.database)
    (project.root / "main.ts").write_text("export const main = 1;")
    provider = ScriptedProvider("cancel")
    sync = Sync(project, store, lambda *_, **__: provider)
    snapshot = sync.start()["snapshot_id"]
    assert provider.started.wait(5)
    assert sync.cancel()
    assert sync.wait(5)["state"] == "cancelled"
    assert store.published() is None
    with pytest.raises(LookupError):
        store.read_source(snapshot, "main.ts")
