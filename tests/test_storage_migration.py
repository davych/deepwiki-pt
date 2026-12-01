import json
import sqlite3
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier, Event
from urllib.parse import parse_qs, urlsplit

import pytest

from deepwiki.migration import open_project_store
from deepwiki.project import Project
from deepwiki.storage import StorageError, Store
from deepwiki.wiki import WikiBuild


LEGACY_SCHEMA = """
CREATE TABLE snapshots (snapshot_id TEXT PRIMARY KEY, captured_at TEXT, published_at TEXT, skipped TEXT, glossary TEXT);
CREATE TABLE state (id INTEGER PRIMARY KEY, current_snapshot TEXT, mcp_enabled INTEGER);
CREATE TABLE sources (id INTEGER PRIMARY KEY, snapshot_id TEXT, path TEXT, text TEXT);
CREATE TABLE wiki_pages (snapshot_id TEXT, page_id TEXT, position INTEGER, title TEXT, summary TEXT, page TEXT);
CREATE TABLE imports (snapshot_id TEXT, source TEXT, target TEXT);
CREATE TABLE symbols (snapshot_id TEXT, path TEXT, name TEXT, line INTEGER);
"""
SOURCE_PATH = "src/年度 报告.ts"
SOURCE_TEXT = 'const ready = true;\nexport const saveReport = "年度报告";\n'
PUBLISHED_AT = "2026-10-03T04:05:06+00:00"
CAPTURED_AT = "2026-10-03T04:00:00+00:00"


@pytest.fixture
def project(tmp_path: Path) -> Project:
    root = tmp_path / "checkout"
    root.mkdir()
    return Project.open(root, initialize=True, data_root=tmp_path / "machine")


@pytest.fixture
def legacy(project: Project) -> Iterator[sqlite3.Connection]:
    active_page = {
        "page_id": "report",
        "title": "Report",
        "summary": "Read the report entry point.",
        "related_page_ids": ["overview"],
        "sections": [{
            "heading": "Save a report",
            "body": "The save entry point is `saveReport`.",
            "evidence": [{"path": SOURCE_PATH, "start_line": 2, "end_line": 2}],
        }],
    }
    overview = {**active_page, "page_id": "overview", "title": "Overview", "related_page_ids": []}
    historical_page = {**overview, "title": "Earlier overview"}
    with closing(sqlite3.connect(project.legacy_database)) as connection:
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA wal_autocheckpoint = 0")
        connection.executescript(LEGACY_SCHEMA)
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        with connection:
            connection.executemany("INSERT INTO snapshots VALUES (?, ?, ?, ?, ?)", [
                ("history", "2026-10-01T04:00:00+00:00", "2026-10-01T04:05:06+00:00", "[]", "[]"),
                ("current", CAPTURED_AT, PUBLISHED_AT, "[]", "[]"),
            ])
            connection.execute("INSERT INTO state VALUES (1, 'current', 1)")
            connection.executemany("INSERT INTO sources VALUES (?, ?, ?, ?)", [
                (1, "history", SOURCE_PATH, "// earlier contents\n"),
                (2, "current", SOURCE_PATH, SOURCE_TEXT),
                (3, "current", "src/another.ts", "// Calls saveReport from its public entry point.\n"),
            ])
            pages = [("history", 0, historical_page), ("current", 0, overview), ("current", 1, active_page)]
            connection.executemany("INSERT INTO wiki_pages VALUES (?, ?, ?, ?, ?, ?)", [
                (snapshot, page["page_id"], position, page["title"], page["summary"], json.dumps(page))
                for snapshot, position, page in pages
            ])
            connection.execute("INSERT INTO imports VALUES (?, ?, ?)", ("current", "src/another.ts", SOURCE_PATH))
            connection.execute("INSERT INTO symbols VALUES (?, ?, ?, ?)", ("current", SOURCE_PATH, "saveReport", 2))
        yield connection


def test_migration_preserves_wal_data_and_snapshot_references(project: Project, legacy: sqlite3.Connection) -> None:
    wal = project.legacy_database.with_name(project.legacy_database.name + "-wal")
    original_database = project.legacy_database.read_bytes()
    original_wal = wal.read_bytes()
    assert original_wal

    store = open_project_store(project)

    assert store.database == project.root / "deepwiki.sqlite3"
    assert store.mcp_enabled()
    assert store.published()["published_at"] == PUBLISHED_AT
    assert store.list_pages()["snapshot_id"] == "current"
    assert store.list_pages()["pages"][1]["page_id"] == "report"
    assert store.read_page("history", "overview")["title"] == "Earlier overview"
    assert store.read_source("history", SOURCE_PATH)["text"] == "// earlier contents\n"
    assert store.read_source("current", SOURCE_PATH)["text"] == SOURCE_TEXT
    assert store.search_code("current", "SAVEREPORT")[0]["path"] == SOURCE_PATH
    assert store.search_code("current", '"年度报告"')[0]["match_line"] == 2

    page = store.read_page("current", "report")
    assert page["related_pages"][0]["title"] == "Overview"
    evidence = urlsplit(page["sections"][0]["evidence"][0]["url"])
    assert parse_qs(evidence.query) == {"snapshot_id": ["current"], "path": [SOURCE_PATH]}
    assert evidence.fragment == "L2"
    with closing(sqlite3.connect(project.database)) as connection:
        assert connection.execute("SELECT captured_at FROM snapshots WHERE snapshot_id = 'current'").fetchone() == (
            CAPTURED_AT,
        )
    assert project.legacy_database.read_bytes() == original_database
    assert wal.read_bytes() == original_wal
    assert open_project_store(project).list_pages()["snapshot_id"] == "current"


def test_concurrent_migrations_reuse_the_complete_root_database(project: Project, legacy: sqlite3.Connection) -> None:
    ready = Barrier(2, timeout=5)

    def migrate() -> dict:
        ready.wait()
        return open_project_store(project).list_pages()

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(migrate)
        second = pool.submit(migrate)
        first_pages = first.result(timeout=15)
        assert second.result(timeout=15) == first_pages
    assert first_pages["snapshot_id"] == "current"
    assert not list(project.root.glob(".deepwiki-db-*"))


def test_migration_keeps_existing_project_store(project: Project, legacy: sqlite3.Connection) -> None:
    root_store = Store(project.database)
    cancel = Event()
    root_store.stage("local", {"local.ts": "const local = true;"}, [], cancel)
    root_store.publish("local", WikiBuild([], [], [], {}), cancel)

    store = open_project_store(project)

    assert store.list_pages()["snapshot_id"] == "local"
    assert store.read_source("local", "local.ts")["text"] == "const local = true;"
    with pytest.raises(LookupError):
        store.list_pages("history")


def test_migration_rejects_unrelated_root_database(project: Project, legacy: sqlite3.Connection) -> None:
    with closing(sqlite3.connect(project.database)) as connection, connection:
        connection.execute("CREATE TABLE notes (text TEXT)")
        connection.execute("INSERT INTO notes VALUES ('a separate database')")
    original = project.database.read_bytes()

    with pytest.raises(StorageError):
        open_project_store(project)

    assert project.database.read_bytes() == original


def test_failed_migration_leaves_no_partial_root_database(project: Project, legacy: sqlite3.Connection) -> None:
    with legacy:
        legacy.execute("UPDATE wiki_pages SET page = '{' WHERE page_id = 'report'")

    with pytest.raises(StorageError):
        open_project_store(project)

    assert not project.database.exists()
    assert not list(project.root.glob(".deepwiki-db-*"))


def test_repeated_source_snapshots_stay_small_and_searchable(project: Project) -> None:
    source = SOURCE_TEXT + "".join(f'export const row{number} = "repeatable";\n' for number in range(25_000))
    store = Store(project.database)
    build = WikiBuild([], [], [], {SOURCE_PATH: [("saveReport", 2)]})
    cancel = Event()
    store.stage("initial", {SOURCE_PATH: source}, [], cancel)
    store.publish("initial", build, cancel)
    initial_size = project.database.stat().st_size

    for snapshot in ("second", "third", "fourth"):
        store.stage(snapshot, {SOURCE_PATH: source}, [], cancel)
        store.publish(snapshot, build, cancel)

    assert initial_size < len(source.encode("utf-8")) // 4
    assert project.database.stat().st_size < initial_size * 1.5
    assert store.read_source("initial", SOURCE_PATH)["text"] == source
    assert store.search_code("fourth", '"年度报告"')[0]["match_line"] == 2
    assert store.search_code("fourth", "年度报")[0]["path"] == SOURCE_PATH
