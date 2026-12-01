import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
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
CREATE TABLE IF NOT EXISTS sources (
    id INTEGER PRIMARY KEY,
    snapshot_id TEXT NOT NULL REFERENCES snapshots(snapshot_id) ON DELETE CASCADE,
    path TEXT NOT NULL,
    text TEXT NOT NULL,
    UNIQUE (snapshot_id, path)
);
CREATE VIRTUAL TABLE IF NOT EXISTS source_fts USING fts5 (
    path, text, content='sources', content_rowid='id', tokenize='trigram'
);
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
    snapshot_id TEXT NOT NULL,
    source TEXT NOT NULL,
    target TEXT NOT NULL,
    PRIMARY KEY (snapshot_id, source, target),
    FOREIGN KEY (snapshot_id, source) REFERENCES sources(snapshot_id, path),
    FOREIGN KEY (snapshot_id, target) REFERENCES sources(snapshot_id, path)
);
CREATE TABLE IF NOT EXISTS symbols (
    snapshot_id TEXT NOT NULL,
    path TEXT NOT NULL,
    name TEXT NOT NULL COLLATE NOCASE,
    line INTEGER NOT NULL CHECK (line >= 1),
    PRIMARY KEY (snapshot_id, name, path, line),
    FOREIGN KEY (snapshot_id, path) REFERENCES sources(snapshot_id, path)
);
"""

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
            with self._connection() as connection:
                connection.execute("PRAGMA journal_mode = WAL")
                connection.executescript(SCHEMA)
        except sqlite3.OperationalError as error:
            if "fts5" in str(error) or "tokenizer" in str(error):
                raise StorageError("当前 Python 的 SQLite 需要支持 FTS5 trigram。") from None
            raise StorageError("无法初始化本地快照数据库。") from None

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database, timeout=15)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:
                yield connection
        finally:
            connection.close()

    def stage(self, snapshot_id: str, files: dict[str, str], skipped: list[dict[str, str]], cancel: Event) -> None:
        try:
            with self._connection() as connection:
                connection.set_progress_handler(cancel.is_set, 10_000)
                _check_cancelled(cancel)
                connection.execute("BEGIN IMMEDIATE")
                # Reclaim an unpublished snapshot left by a stopped panel process.
                connection.execute(
                    "DELETE FROM snapshots WHERE published_at IS NULL AND julianday(captured_at) < julianday('now', '-1 day')",
                )
                connection.execute(
                    "INSERT INTO snapshots (snapshot_id, captured_at, skipped) VALUES (?, ?, ?)",
                    (snapshot_id, _timestamp(), _json(skipped)),
                )
                connection.executemany(
                    "INSERT INTO sources (snapshot_id, path, text) VALUES (?, ?, ?)",
                    ((snapshot_id, path, text) for path, text in files.items()),
                )
                _check_cancelled(cancel)
        except sqlite3.Error:
            _check_cancelled(cancel)
            raise StorageError("无法保存已冻结的项目源码。") from None

    def discard(self, snapshot_id: str) -> None:
        with self._connection() as connection:
            connection.execute("DELETE FROM snapshots WHERE snapshot_id = ? AND published_at IS NULL", (snapshot_id,))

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
                connection.execute(
                    "INSERT INTO source_fts (rowid, path, text) "
                    "SELECT id, path, text FROM sources WHERE snapshot_id = ?", (snapshot_id,),
                )
                connection.executemany(
                    "INSERT INTO wiki_pages VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        (snapshot_id, page["page_id"], position, page["title"], page["summary"], _json(page))
                        for position, page in enumerate(wiki.pages)
                    ),
                )
                connection.executemany(
                    "INSERT OR IGNORE INTO imports VALUES (?, ?, ?)",
                    ((snapshot_id, source, target) for source, target in wiki.imports),
                )
                connection.executemany(
                    "INSERT OR IGNORE INTO symbols VALUES (?, ?, ?, ?)",
                    (
                        (snapshot_id, path, name, line)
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
        except sqlite3.Error:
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
                "SELECT page_id, title, summary FROM wiki_pages WHERE snapshot_id = ? ORDER BY position",
                (snapshot_id,),
            ).fetchall()
        return {"snapshot_id": snapshot_id, "pages": [dict(page) for page in pages]}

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
                """SELECT so.path, so.text FROM sources so JOIN snapshots s ON so.snapshot_id = s.snapshot_id
                   WHERE so.snapshot_id = ? AND so.path = ? AND s.published_at IS NOT NULL""", (snapshot_id, path),
            ).fetchone()
        if row is None:
            raise LookupError("所选快照中没有此源码文件。")
        return {"snapshot_id": snapshot_id, **dict(row)}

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
                """SELECT s.path, s.text, sy.line FROM symbols sy JOIN sources s
                   ON sy.snapshot_id = s.snapshot_id AND sy.path = s.path
                   WHERE sy.snapshot_id = ? AND sy.name = ? ORDER BY s.path, sy.line LIMIT ?""",
                (snapshot_id, query, limit),
            )
            for row in exact_symbols:
                lines = row["text"].split("\n")
                if row["line"] <= len(lines):
                    results.append(_snippet(snapshot_id, row["path"], lines, row["line"], folded_query))
                    seen.add((row["path"], row["line"]))
            for candidate in _search_candidates(connection, snapshot_id, query):
                if len(results) >= limit:
                    break
                path = candidate["path"]
                lines = candidate["text"].split("\n")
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


def _require_snapshot(connection: sqlite3.Connection, snapshot_id: str) -> None:
    if connection.execute(
        "SELECT 1 FROM snapshots WHERE snapshot_id = ? AND published_at IS NOT NULL", (snapshot_id,),
    ).fetchone() is None:
        raise LookupError("快照不存在。")


def _search_candidates(connection: sqlite3.Connection, snapshot_id: str, query: str) -> sqlite3.Cursor:
    if len(query) < 3:
        # The trigram index has no entries for one- and two-character queries.
        return connection.execute("SELECT path, text FROM sources WHERE snapshot_id = ? ORDER BY path", (snapshot_id,))
    literal = '"' + query.replace('"', '""') + '"'
    return connection.execute(
        """SELECT s.path, s.text FROM source_fts JOIN sources s ON source_fts.rowid = s.id
           WHERE s.snapshot_id = ? AND source_fts MATCH ?
           ORDER BY (s.path = ? COLLATE NOCASE) DESC, rank, s.path""",
        (snapshot_id, literal, query),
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
