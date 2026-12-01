"""Copy legacy machine-local snapshots into the project database."""

from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile
from threading import Event

from .project import Project
from .storage import StorageError, Store
from .wiki import WikiBuild


def open_project_store(project: Project) -> Store:
    destination = project.database
    legacy = project.legacy_database
    if destination.exists() or destination.is_symlink() or not legacy.exists():
        return Store(destination)

    temporary = None
    try:
        if legacy.is_symlink() or not legacy.is_file():
            raise StorageError("旧版 DeepWiki 数据库必须是普通文件。")
        with NamedTemporaryFile(dir=destination.parent, prefix=".deepwiki-db-", delete=False) as file:
            temporary = Path(file.name)
        _copy_published_snapshots(legacy, Store(temporary))
        try:
            # A concurrent opener may have installed its own complete database first.
            destination.hardlink_to(temporary)
        except FileExistsError:
            pass
    except StorageError:
        raise
    except (OSError, sqlite3.Error, ValueError):
        raise StorageError("无法迁移旧版 DeepWiki 数据库。") from None
    finally:
        if temporary is not None:
            for suffix in ("", "-wal", "-shm", "-journal"):
                temporary.with_name(temporary.name + suffix).unlink(missing_ok=True)

    return Store(destination)


def _copy_published_snapshots(legacy: Path, destination: Store) -> None:
    cancel = Event()
    with closing(sqlite3.connect(legacy.as_uri() + "?mode=ro", uri=True, timeout=15)) as source:
        source.row_factory = sqlite3.Row
        source.execute("BEGIN")
        state = source.execute("SELECT current_snapshot, mcp_enabled FROM state WHERE id = 1").fetchone()
        if state is None:
            raise StorageError("旧版 DeepWiki 数据库缺少项目信息。")
        snapshots = source.execute(
            "SELECT * FROM snapshots WHERE published_at IS NOT NULL ORDER BY published_at, snapshot_id",
        ).fetchall()
        for snapshot in snapshots:
            snapshot_id = snapshot["snapshot_id"]
            files = dict(source.execute("SELECT path, text FROM sources WHERE snapshot_id = ?", (snapshot_id,)))
            destination.stage(snapshot_id, files, json.loads(snapshot["skipped"]), cancel)
            destination.publish(snapshot_id, _read_wiki(source, snapshot), cancel)

    with closing(sqlite3.connect(destination.database, timeout=15)) as connection, connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executemany(
            "UPDATE snapshots SET captured_at = ?, published_at = ? WHERE snapshot_id = ?",
            ((snapshot["captured_at"], snapshot["published_at"], snapshot["snapshot_id"]) for snapshot in snapshots),
        )
        connection.execute(
            "UPDATE state SET current_snapshot = ?, mcp_enabled = ? WHERE id = 1",
            (state["current_snapshot"], state["mcp_enabled"]),
        )


def _read_wiki(source: sqlite3.Connection, snapshot: sqlite3.Row) -> WikiBuild:
    snapshot_id = snapshot["snapshot_id"]
    pages = [
        json.loads(row[0])
        for row in source.execute("SELECT page FROM wiki_pages WHERE snapshot_id = ? ORDER BY position", (snapshot_id,))
    ]
    imports = [
        (row["source"], row["target"])
        for row in source.execute("SELECT source, target FROM imports WHERE snapshot_id = ?", (snapshot_id,))
    ]
    symbols = defaultdict(list)
    for path, name, line in source.execute("SELECT path, name, line FROM symbols WHERE snapshot_id = ?", (snapshot_id,)):
        symbols[path].append((name, line))
    return WikiBuild(pages, json.loads(snapshot["glossary"] or "[]"), imports, dict(symbols))
