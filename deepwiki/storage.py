import json
import os
import sqlite3
import stat
import zlib
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Iterator
from urllib.parse import urlencode

if TYPE_CHECKING:
    from .wiki import WikiBuild


SCHEMA = """
CREATE TABLE IF NOT EXISTS snapshots (
    snapshot_id TEXT PRIMARY KEY,
    captured_at TEXT NOT NULL,
    published_at TEXT,
    skipped TEXT NOT NULL,
    glossary TEXT
);
CREATE TABLE IF NOT EXISTS state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    current_snapshot TEXT REFERENCES snapshots(snapshot_id),
    mcp_enabled INTEGER NOT NULL DEFAULT 0 CHECK (mcp_enabled IN (0, 1))
);
INSERT OR IGNORE INTO state (id) VALUES (1);
CREATE TABLE IF NOT EXISTS contents (
    hash BLOB PRIMARY KEY,
    data BLOB NOT NULL
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS sources (
    id INTEGER PRIMARY KEY,
    snapshot_id TEXT NOT NULL REFERENCES snapshots(snapshot_id) ON DELETE CASCADE,
    path TEXT NOT NULL,
    content_hash BLOB NOT NULL REFERENCES contents(hash),
    UNIQUE (snapshot_id, path)
);
CREATE INDEX IF NOT EXISTS sources_by_content ON sources(content_hash);
CREATE TABLE IF NOT EXISTS wiki_pages (
    snapshot_id TEXT NOT NULL REFERENCES snapshots(snapshot_id),
    page_id TEXT NOT NULL,
    position INTEGER NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    page TEXT NOT NULL,
    PRIMARY KEY (snapshot_id, page_id)
);
CREATE TABLE IF NOT EXISTS imports (
    source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    target_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    PRIMARY KEY (source_id, target_id)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS symbols (
    source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    name TEXT NOT NULL COLLATE NOCASE,
    line INTEGER NOT NULL CHECK (line >= 1),
    PRIMARY KEY (name, source_id, line)
) WITHOUT ROWID;
"""

SYNC_CHECKPOINT_SCHEMA = """
CREATE TABLE IF NOT EXISTS sync_checkpoints (
    snapshot_id TEXT PRIMARY KEY REFERENCES snapshots(snapshot_id) ON DELETE CASCADE,
    updated_at TEXT NOT NULL,
    checkpoint TEXT NOT NULL
)
"""

APPLICATION_ID = 0x4457494B  # DWIK
SCHEMA_VERSION = 1
MAX_RESULTS = 24
MAX_QUERY_LENGTH = 300
CONTEXT_LINES = 2
MAX_LINE_LENGTH = 600


class StorageError(ValueError):
    category = "storage"


class PublicationCancelled(StorageError):
    category = "cancelled"


class Store:
    def __init__(self, database: Path) -> None:
        self.database = database
        try:
            _reserve_database_file(database)
            with self._connection() as connection:
                if not _is_owned_database(connection):
                    _initialize_empty_database(connection)
                if connection.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
                    raise StorageError("当前版本无法读取此 DeepWiki 数据库。")
                connection.execute("CREATE INDEX IF NOT EXISTS imports_by_target ON imports(target_id)")
                connection.execute("CREATE INDEX IF NOT EXISTS symbols_by_source ON symbols(source_id)")
                connection.execute(SYNC_CHECKPOINT_SCHEMA)
                connection.execute("PRAGMA journal_mode = WAL")
        except (OSError, sqlite3.DatabaseError):
            raise StorageError("无法初始化本地快照数据库。") from None

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        uri = self.database.absolute().as_uri() + "?mode=rw"
        connection = sqlite3.connect(uri, uri=True, timeout=15)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:
                yield connection
        finally:
            connection.close()

    def stage(
        self, snapshot_id: str, files: dict[str, str], skipped: list[dict[str, str]], cancel: Event,
        *, checkpoint: dict | None = None,
    ) -> None:
        try:
            with self._connection() as connection:
                connection.set_progress_handler(cancel.is_set, 10_000)
                _check_cancelled(cancel)
                connection.execute("BEGIN IMMEDIATE")
                # Reclaim an unpublished snapshot left by a stopped panel process.
                retired = connection.execute(
                    """DELETE FROM snapshots WHERE published_at IS NULL
                       AND julianday(captured_at) < julianday('now', '-1 day')
                       AND snapshot_id NOT IN (SELECT snapshot_id FROM sync_checkpoints)""",
                )
                if retired.rowcount:
                    _discard_unreferenced_contents(connection)
                connection.execute(
                    "INSERT INTO snapshots (snapshot_id, captured_at, skipped) VALUES (?, ?, ?)",
                    (snapshot_id, _timestamp(), _json(skipped)),
                )
                for path, text in files.items():
                    _check_cancelled(cancel)
                    content = text.encode("utf-8")
                    digest = sha256(content).digest()
                    if not connection.execute("SELECT 1 FROM contents WHERE hash = ?", (digest,)).fetchone():
                        connection.execute("INSERT INTO contents VALUES (?, ?)", (digest, zlib.compress(content, level=3)))
                    connection.execute(
                        "INSERT INTO sources (snapshot_id, path, content_hash) VALUES (?, ?, ?)",
                        (snapshot_id, path, digest),
                    )
                if checkpoint is not None:
                    connection.execute(
                        "INSERT INTO sync_checkpoints VALUES (?, ?, ?)", (snapshot_id, _timestamp(), _json(checkpoint)),
                    )
                    # An explicit fresh build replaces the previous draft only once its capture is safe.
                    connection.execute(
                        """DELETE FROM snapshots WHERE published_at IS NULL AND snapshot_id != ?
                           AND snapshot_id IN (SELECT snapshot_id FROM sync_checkpoints)""", (snapshot_id,),
                    )
                    _discard_unreferenced_contents(connection)
                _check_cancelled(cancel)
        except sqlite3.Error:
            _check_cancelled(cancel)
            raise StorageError("无法保存已冻结的项目源码。") from None

    def save_sync_checkpoint(self, snapshot_id: str, checkpoint: dict) -> None:
        try:
            with self._connection() as connection:
                updated = connection.execute(
                    "UPDATE sync_checkpoints SET updated_at = ?, checkpoint = ? WHERE snapshot_id = ?",
                    (_timestamp(), _json(checkpoint), snapshot_id),
                )
                if not updated.rowcount:
                    raise StorageError("未找到可保存进度的源码快照。")
        except sqlite3.Error:
            raise StorageError("无法保存同步进度。") from None

    def pending_sync(self) -> tuple[str, dict] | None:
        with self._connection() as connection:
            row = connection.execute(
                """SELECT c.snapshot_id, c.checkpoint FROM sync_checkpoints c
                   JOIN snapshots s ON s.snapshot_id = c.snapshot_id WHERE s.published_at IS NULL
                   ORDER BY c.updated_at DESC LIMIT 1""",
            ).fetchone()
        return (row["snapshot_id"], json.loads(row["checkpoint"])) if row else None

    def staged_sources(self, snapshot_id: str) -> dict[str, str]:
        with self._connection() as connection:
            if not connection.execute(
                "SELECT 1 FROM sync_checkpoints WHERE snapshot_id = ?", (snapshot_id,),
            ).fetchone():
                raise StorageError("未找到可继续的源码快照。")
            rows = connection.execute(
                """SELECT s.path, c.data FROM sources s JOIN contents c ON c.hash = s.content_hash
                   WHERE s.snapshot_id = ? ORDER BY s.path""", (snapshot_id,),
            ).fetchall()
        return {row["path"]: _source_text(row["data"]) for row in rows}

    def discard(self, snapshot_id: str) -> None:
        with self._connection() as connection:
            removed = connection.execute("DELETE FROM snapshots WHERE snapshot_id = ? AND published_at IS NULL", (snapshot_id,))
            if removed.rowcount:
                _discard_unreferenced_contents(connection)

    def publish(self, snapshot_id: str, wiki: "WikiBuild", cancel: Event) -> None:
        try:
            with self._connection() as connection:
                connection.set_progress_handler(cancel.is_set, 10_000)
                _check_cancelled(cancel)
                connection.execute("BEGIN IMMEDIATE")
                if connection.execute(
                    "SELECT 1 FROM snapshots WHERE snapshot_id = ? AND published_at IS NULL", (snapshot_id,),
                ).fetchone() is None:
                    raise StorageError("未找到待发布的源码快照。")
                source_ids = dict(connection.execute("SELECT path, id FROM sources WHERE snapshot_id = ?", (snapshot_id,)))
                connection.executemany(
                    "INSERT INTO wiki_pages VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        (snapshot_id, page["page_id"], position, page["title"], page["summary"], _json(page))
                        for position, page in enumerate(wiki.pages)
                    ),
                )
                connection.executemany(
                    "INSERT OR IGNORE INTO imports (source_id, target_id) VALUES (?, ?)",
                    ((source_ids[source], source_ids[target]) for source, target in wiki.imports),
                )
                connection.executemany(
                    "INSERT OR IGNORE INTO symbols (source_id, name, line) VALUES (?, ?, ?)",
                    (
                        (source_ids[path], name, line)
                        for path, symbols in wiki.symbols.items()
                        for name, line in symbols
                    ),
                )
                _check_cancelled(cancel)
                connection.execute(
                    "UPDATE snapshots SET published_at = ?, glossary = ? WHERE snapshot_id = ?",
                    (_timestamp(), _json(wiki.glossary), snapshot_id),
                )
                connection.execute("UPDATE state SET current_snapshot = ? WHERE id = 1", (snapshot_id,))
                connection.execute("DELETE FROM sync_checkpoints WHERE snapshot_id = ?", (snapshot_id,))
        except (sqlite3.Error, KeyError):
            _check_cancelled(cancel)
            raise StorageError("无法将新快照发布到本地数据库。") from None

    def published(self) -> dict | None:
        with self._connection() as connection:
            snapshot = connection.execute(
                """SELECT s.snapshot_id, s.published_at, s.skipped,
                       (SELECT COUNT(*) FROM sources WHERE snapshot_id = s.snapshot_id) AS file_count,
                       (SELECT COUNT(*) FROM wiki_pages WHERE snapshot_id = s.snapshot_id) AS page_count
                   FROM snapshots s JOIN state ON s.snapshot_id = state.current_snapshot""",
            ).fetchone()
        if not snapshot:
            return None
        return {**dict(snapshot), "skipped": json.loads(snapshot["skipped"])}

    def list_pages(self, snapshot_id: str | None = None) -> dict:
        with self._connection() as connection:
            if snapshot_id is None:
                snapshot_id = connection.execute("SELECT current_snapshot FROM state WHERE id = 1").fetchone()[0]
                if snapshot_id is None:
                    return {"snapshot_id": None, "pages": []}
            _require_snapshot(connection, snapshot_id)
            pages = connection.execute(
                """SELECT page_id, title, summary, json_extract(page, '$.group_id') AS group_id,
                          json_extract(page, '$.group_title') AS group_title
                   FROM wiki_pages WHERE snapshot_id = ? ORDER BY position""",
                (snapshot_id,),
            ).fetchall()
        entries = []
        for page in pages:
            entry = dict(page)
            if not entry["group_id"] or not entry["group_title"]:
                del entry["group_id"], entry["group_title"]
            entries.append(entry)
        return {"snapshot_id": snapshot_id, "pages": entries}

    def read_page(self, snapshot_id: str, page_id: str) -> dict:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT page FROM wiki_pages WHERE snapshot_id = ? AND page_id = ?", (snapshot_id, page_id),
            ).fetchone()
            if row is None:
                raise LookupError("所选快照中没有此 Wiki 页面。")
            page = json.loads(row["page"])
            titles = dict(connection.execute(
                "SELECT page_id, title FROM wiki_pages WHERE snapshot_id = ?", (snapshot_id,),
            ))
        page["snapshot_id"] = snapshot_id
        page["related_pages"] = [
            {"page_id": related, "title": titles[related], "url": _page_url(snapshot_id, related)}
            for related in page["related_page_ids"]
        ]
        for section in page["sections"]:
            for reference in section["evidence"]:
                reference["snapshot_id"] = snapshot_id
                reference["url"] = _source_url(snapshot_id, reference["path"], reference["start_line"])
        return page

    def read_source(self, snapshot_id: str, path: str) -> dict:
        with self._connection() as connection:
            row = connection.execute(
                """SELECT so.path, c.data FROM sources so JOIN snapshots s ON so.snapshot_id = s.snapshot_id
                   JOIN contents c ON c.hash = so.content_hash
                   WHERE so.snapshot_id = ? AND so.path = ? AND s.published_at IS NOT NULL""", (snapshot_id, path),
            ).fetchone()
        if row is None:
            raise LookupError("所选快照中没有此源码文件。")
        return {"snapshot_id": snapshot_id, "path": row["path"], "text": _source_text(row["data"])}

    def search_code(self, snapshot_id: str, query: str, limit: int = 12) -> list[dict]:
        query = query.strip()
        if len(query) > MAX_QUERY_LENGTH or any(character in query for character in "\n\r\0"):
            raise ValueError(f"请输入一行搜索文本，最长 {MAX_QUERY_LENGTH} 个字符。")
        if not query:
            return []
        limit = min(limit, MAX_RESULTS)
        if limit <= 0:
            return []

        results: list[dict] = []
        seen: set[tuple[str, int]] = set()
        folded_query = query.casefold()
        with self._connection() as connection:
            _require_snapshot(connection, snapshot_id)
            exact_symbols = connection.execute(
                """SELECT s.path, s.content_hash, sy.line FROM symbols sy JOIN sources s ON s.id = sy.source_id
                   WHERE s.snapshot_id = ? AND sy.name = ? ORDER BY s.path, sy.line""", (snapshot_id, query),
            ).fetchall()
            if len(exact_symbols) > 1:
                paths = {row["path"] for row in connection.execute("SELECT path FROM sources WHERE snapshot_id = ?", (snapshot_id,))}
                mirrors = generated_mirrors(paths)
                exact_symbols.sort(key=lambda row: row["path"] in mirrors)
            for row in exact_symbols[:limit]:
                data = connection.execute("SELECT data FROM contents WHERE hash = ?", (row["content_hash"],)).fetchone()
                lines = _source_text(data["data"]).split("\n")
                if row["line"] <= len(lines):
                    results.append(_snippet(snapshot_id, row["path"], lines, row["line"], folded_query))
                    seen.add((row["path"], row["line"]))
            if len(results) >= limit:
                return results
            for candidate in _search_candidates(connection, snapshot_id, folded_query):
                if len(results) >= limit:
                    break
                path = candidate["path"]
                source = _source_text(candidate["data"])
                if folded_query not in path.casefold() and folded_query not in source.casefold():
                    continue
                lines = source.split("\n")
                for line in _matching_lines(lines, path, folded_query):
                    if (path, line) not in seen:
                        results.append(_snippet(snapshot_id, path, lines, line, folded_query))
                    if len(results) >= limit:
                        break
        return results

    def mcp_enabled(self) -> bool:
        with self._connection() as connection:
            return bool(connection.execute("SELECT mcp_enabled FROM state WHERE id = 1").fetchone()[0])

    def set_mcp_enabled(self, enabled: bool) -> None:
        with self._connection() as connection:
            connection.execute("UPDATE state SET mcp_enabled = ? WHERE id = 1", (int(enabled),))


def _reserve_database_file(database: Path) -> None:
    try:
        fd = os.open(database, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        if not stat.S_ISREG(database.lstat().st_mode):
            raise StorageError("项目数据库必须是普通文件。") from None
    else:
        os.close(fd)


def _is_owned_database(connection: sqlite3.Connection) -> bool:
    application_id, has_objects = connection.execute(
        "SELECT application_id, EXISTS (SELECT 1 FROM sqlite_schema) FROM pragma_application_id",
    ).fetchone()
    if application_id == APPLICATION_ID:
        return True
    if application_id or has_objects:
        raise StorageError("项目数据库文件已被其他应用使用，请先保留并移开现有文件。")
    return False


def _initialize_empty_database(connection: sqlite3.Connection) -> None:
    connection.execute("BEGIN IMMEDIATE")
    if not _is_owned_database(connection):
        for statement in SCHEMA.strip().rstrip(";").split(";"):
            connection.execute(statement)
        connection.execute(f"PRAGMA application_id = {APPLICATION_ID}")
        connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    connection.commit()


def _discard_unreferenced_contents(connection: sqlite3.Connection) -> None:
    connection.execute(
        "DELETE FROM contents WHERE NOT EXISTS (SELECT 1 FROM sources WHERE content_hash = contents.hash)",
    )


def _source_text(data: bytes) -> str:
    try:
        return zlib.decompress(data).decode("utf-8")
    except (TypeError, UnicodeDecodeError, zlib.error):
        raise StorageError("本地快照的源文件内容已损坏。") from None


def _require_snapshot(connection: sqlite3.Connection, snapshot_id: str) -> None:
    if connection.execute(
        "SELECT 1 FROM snapshots WHERE snapshot_id = ? AND published_at IS NOT NULL", (snapshot_id,),
    ).fetchone() is None:
        raise LookupError("快照不存在。")


def generated_mirrors(paths: set[str]) -> set[str]:
    """Recognize compiler mirrors when a declaration and typed implementation both exist."""
    generated = set()
    for path in paths:
        for suffix, declaration, typed in (
            (".js", ".d.ts", (".ts", ".tsx")),
            (".mjs", ".d.mts", (".mts",)),
            (".cjs", ".d.cts", (".cts",)),
        ):
            if not path.endswith(suffix):
                continue
            stem = path.removesuffix(suffix)
            if stem + declaration in paths and any(stem + extension in paths for extension in typed):
                generated.update((path, stem + declaration))
    return generated


def _search_candidates(connection: sqlite3.Connection, snapshot_id: str, folded_query: str) -> Iterator[sqlite3.Row]:
    connection.create_function("casefold", 1, str.casefold, deterministic=True)
    for exact_path in (True, False):
        yield from connection.execute(
            """SELECT s.path, c.data FROM sources s JOIN contents c ON c.hash = s.content_hash
               WHERE s.snapshot_id = ? AND (casefold(s.path) = ?) = ? ORDER BY s.path""",
            (snapshot_id, folded_query, exact_path),
        )


def _matching_lines(lines: list[str], path: str, folded_query: str) -> Iterator[int]:
    match_line = 0
    for number, line in enumerate(lines, start=1):
        if folded_query in line.casefold() and (not match_line or number > match_line + CONTEXT_LINES):
            yield number
            match_line = number
    if not match_line and folded_query in path.casefold():
        yield 1


def _snippet(snapshot_id: str, path: str, lines: list[str], line: int, query: str) -> dict:
    start = max(1, line - CONTEXT_LINES)
    end = min(len(lines), line + CONTEXT_LINES)
    return {
        "snapshot_id": snapshot_id,
        "path": path,
        "start_line": start,
        "end_line": end,
        "match_line": line,
        "text": "\n".join(_excerpt(content, query) for content in lines[start - 1:end]),
        "url": _source_url(snapshot_id, path, line),
    }


def _excerpt(line: str, query: str) -> str:
    if len(line) <= MAX_LINE_LENGTH:
        return line
    start = max(0, line.casefold().find(query) - MAX_LINE_LENGTH // 3)
    excerpt = line[start:start + MAX_LINE_LENGTH]
    return ("…" if start else "") + excerpt + ("…" if start + len(excerpt) < len(line) else "")


def _source_url(snapshot_id: str, path: str, line: int) -> str:
    query = urlencode({"snapshot_id": snapshot_id, "path": path})
    return f"/?{query}#L{line}"


def _page_url(snapshot_id: str, page_id: str) -> str:
    return "/?" + urlencode({"snapshot_id": snapshot_id, "page_id": page_id})


def _check_cancelled(cancel: Event) -> None:
    if cancel.is_set():
        raise PublicationCancelled("同步已取消。")


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
