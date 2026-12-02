"""Index and retrieve original passages from frozen project sources."""

import json
import logging
import re
from array import array
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from heapq import nlargest
from math import sqrt
from threading import Event

from .embedding import MAX_BATCH_SIZE, EmbeddingError, OllamaEmbedder, discover_embedder
from .storage import MAX_RESULTS, Store, _check_cancelled, _source_text, _source_url, generated_mirrors
from .wiki_evidence import MAX_LINE_CHARS, _terms


logger = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS semantic_snapshots (
    snapshot_id TEXT PRIMARY KEY REFERENCES snapshots(snapshot_id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    digest TEXT NOT NULL,
    dimensions INTEGER NOT NULL,
    format INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS semantic_files (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL,
    content_hash BLOB NOT NULL REFERENCES contents(hash) ON DELETE CASCADE,
    model TEXT NOT NULL,
    digest TEXT NOT NULL,
    dimensions INTEGER NOT NULL,
    format INTEGER NOT NULL,
    UNIQUE (path, content_hash, model, digest, dimensions, format)
);
CREATE INDEX IF NOT EXISTS semantic_files_by_content ON semantic_files(content_hash);
CREATE TABLE IF NOT EXISTS semantic_passages (
    file_id INTEGER NOT NULL REFERENCES semantic_files(id) ON DELETE CASCADE,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    vector BLOB NOT NULL,
    norm REAL NOT NULL,
    PRIMARY KEY (file_id, start_line)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS semantic_wiki_cues (
    snapshot_id TEXT NOT NULL REFERENCES snapshots(snapshot_id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    kind TEXT NOT NULL,
    model TEXT NOT NULL,
    digest TEXT NOT NULL,
    dimensions INTEGER NOT NULL,
    format INTEGER NOT NULL,
    citations TEXT NOT NULL,
    vector BLOB NOT NULL,
    norm REAL NOT NULL,
    PRIMARY KEY (snapshot_id, position)
) WITHOUT ROWID;
"""
# Bump the format when passage boundaries or vector encoding change.
INDEX_FORMAT = 2
BATCH_SIZE = MAX_BATCH_SIZE
FILES_PER_CHECKPOINT = 16
PASSAGE_LINES = 40
PASSAGE_CHARS = 1_550
OVERLAP_LINES = 7
MAX_WIKI_CANDIDATES = 10
MIN_EVIDENCE_SCORE = 0.30
MIN_SEARCH_SCORE = 0.25
WIKI_CUES = 18
MAX_WIKI_BODY_CHARS = 1200
EXACT_QUERY = re.compile(r"[\w.$:/\\-]+", re.ASCII)
QUERY_STOPWORDS = frozenset({
    "about", "and", "are", "before", "does", "for", "from", "how", "into", "same", "that", "the",
    "them", "then", "these", "they", "this", "use", "what", "when", "where", "which", "with", "without",
})

EvidenceSpan = tuple[str, int, int, str]


@dataclass(frozen=True)
class _Passage:
    path: str
    first: int
    last: int
    vector: array
    norm: float


def _passages(text: str) -> Iterable[tuple[int, int, str]]:
    lines = [line.removesuffix("\r") for line in text.split("\n")]
    start = 0
    while start < len(lines):
        if not lines[start].strip():
            start += 1
            continue
        end, length = start, 0
        while end < min(len(lines), start + PASSAGE_LINES):
            length += min(len(lines[end]), MAX_LINE_CHARS) + 1
            if length > PASSAGE_CHARS:
                break
            end += 1
        last = end
        while last > start and not lines[last - 1].strip():
            last -= 1
        yield start + 1, last, "\n".join(line[:MAX_LINE_CHARS] for line in lines[start:last])
        if end == len(lines):
            break
        start = end - min(OVERLAP_LINES, (end - start) // 3)


def _quantize(vector: Sequence[float]) -> tuple[array, float]:
    # Scale each vector to use the int8 range, then keep its norm for cosine scoring.
    peak = max(map(abs, vector))
    if peak == 0:
        raise EmbeddingError("Ollama 返回了空方向向量。")
    quantized = array("b", (round(value * 127 / peak) for value in vector))
    return quantized, sqrt(sum(value * value for value in quantized))


def _score(query: array, query_norm: float, passage: _Passage) -> float:
    dot = sum(left * right for left, right in zip(query, passage.vector))
    return dot / (query_norm * passage.norm)


def _nearest(
    passages: Iterable[_Passage], vector: Sequence[float], pool_size: int, floor: float,
) -> list[tuple[float, _Passage]]:
    query, norm = _quantize(vector)
    ranked = nlargest(
        pool_size,
        ((_score(query, norm, passage), passage) for passage in passages),
        key=lambda entry: entry[0],
    )
    return [(score, passage) for score, passage in ranked if score >= floor]


def _diversify(
    ranked: list[tuple[float, _Passage]], limit: int, *, share_by_path: dict[str, float] | None = None,
) -> list[_Passage]:
    selected = []
    by_path = defaultdict(list)
    shares = share_by_path or {}

    def adjusted(entry: tuple[float, _Passage]) -> float:
        score, passage = entry
        path = passage.path
        return score - 0.025 * len(by_path[path]) * (1 - shares.get(path, 0))

    while ranked and len(selected) < limit:
        best = max(range(len(ranked)), key=lambda index: adjusted(ranked[index]))
        _, passage = ranked.pop(best)
        selected.append(passage)
        by_path[passage.path].append(passage)
        ranked = [
            (score, candidate) for score, candidate in ranked
            if candidate.path != passage.path or not _mostly_overlaps(candidate, passage)
        ]
    return selected


def _mostly_overlaps(first: _Passage, second: _Passage) -> bool:
    intersection = min(first.last, second.last) - max(first.first, second.first) + 1
    shorter_length = min(first.last - first.first, second.last - second.first) + 1
    return intersection * 2 >= shorter_length


def _search_terms(text: str) -> set[str]:
    terms = _terms(text) - QUERY_STOPWORDS
    # Compare everyday English inflections with the base forms often used in identifiers.
    return {
        re.sub(r"(?:ing|ed|s)$", "", term).removesuffix("e") if term.isascii() and len(term) >= 5 else term
        for term in terms
    }


def _wiki_passages(pages: list[dict]) -> Iterable[tuple[str, str, list[tuple[str, int, int]]]]:
    for page in pages:
        title = page["title"]
        heading = "\n".join(part for part in (title, page.get("question")) if part)
        for section in page["sections"]:
            refs = [(ref["path"], ref["start_line"], ref["end_line"]) for ref in section["evidence"]]
            if refs:
                yield (
                    "section",
                    f"{heading}\n{section['heading']}\n{section['body'][:MAX_WIKI_BODY_CHARS]}",
                    refs,
                )
        for step in page.get("flow", ()):
            yield "flow", f"{title}\n{step['label']}", [(step["path"], step["start_line"], step["end_line"])]


class SemanticIndex:
    """Use an optional local embedding model alongside the existing exact lookup."""

    def __init__(
        self, store: Store, resolve: Callable[[str | None], OllamaEmbedder | None] = discover_embedder,
    ) -> None:
        self.store = store
        self._resolve = resolve
        with store._connection() as connection:
            connection.executescript(SCHEMA)

    def build(
        self, snapshot_id: str, cancel: Event, progress: Callable[[str, int, int], None] | None = None,
    ) -> bool:
        """Index an existing capture. Only expose a model when all its passages are ready."""
        _check_cancelled(cancel)
        model = self._resolve(None)
        _check_cancelled(cancel)
        if model is None:
            return False
        key = (model.name, model.digest, model.dimensions, INDEX_FORMAT)
        with self.store._connection() as connection:
            rows = connection.execute(
                """SELECT s.path, s.content_hash, sf.id AS cached
                   FROM sources s LEFT JOIN semantic_files sf
                   ON sf.path = s.path AND sf.content_hash = s.content_hash
                   AND (sf.model, sf.digest, sf.dimensions, sf.format) = (?, ?, ?, ?)
                   WHERE s.snapshot_id = ? ORDER BY s.path""",
                (*key, snapshot_id),
            ).fetchall()
        mirrors = generated_mirrors({row["path"] for row in rows})
        if not rows:
            return False
        missing = [(row["path"], row["content_hash"]) for row in rows if row["path"] not in mirrors and row["cached"] is None]
        if progress:
            progress("embedding", 0, len(missing))

        try:
            for start in range(0, len(missing), FILES_PER_CHECKPOINT):
                _check_cancelled(cancel)
                group = missing[start:start + FILES_PER_CHECKPOINT]
                self._index_files(group, model, key, cancel)
                if progress:
                    progress("embedding", start + len(group), len(missing))
        except EmbeddingError:
            logger.warning("Ollama embedding index unavailable for snapshot %s", snapshot_id, exc_info=True)
            return False
        current = self._resolve(model.name) if missing else model
        if current is None or (current.name, current.digest, current.dimensions) != key[:3]:
            return False
        with self.store._connection() as connection:
            _check_cancelled(cancel)
            connection.execute(
                "INSERT OR REPLACE INTO semantic_snapshots VALUES (?, ?, ?, ?, ?)", (snapshot_id, *key),
            )
            _check_cancelled(cancel)
        return True

    def _index_files(
        self, group: list[tuple[str, bytes]], model: OllamaEmbedder, key: tuple[str, str, int, int], cancel: Event,
    ) -> None:
        encoded: dict[str, list[tuple[int, int, bytes, float]]] = {path: [] for path, _ in group}
        passages = []
        with self.store._connection() as connection:
            for path, digest in group:
                _check_cancelled(cancel)
                row = connection.execute("SELECT data FROM contents WHERE hash = ?", (digest,)).fetchone()
                passages.extend((path, first, last, text) for first, last, text in _passages(_source_text(row["data"])))
        for start in range(0, len(passages), BATCH_SIZE):
            _check_cancelled(cancel)
            batch = passages[start:start + BATCH_SIZE]
            texts = [f"{path}\n{text}" for path, _, _, text in batch]
            try:
                vectors = model.embed(texts)
            except EmbeddingError:
                _check_cancelled(cancel)
                # Preserve completed files and retry a transient failure with smaller requests.
                middle = max(1, len(texts) // 2)
                vectors = model.embed(texts[:middle])
                _check_cancelled(cancel)
                if middle < len(texts):
                    vectors.extend(model.embed(texts[middle:]))
            for (path, first, last, _), vector in zip(batch, vectors, strict=True):
                packed, norm = _quantize(vector)
                encoded[path].append((first, last, packed.tobytes(), norm))
        with self.store._connection() as connection:
            _check_cancelled(cancel)
            connection.execute("BEGIN IMMEDIATE")
            for path, digest in group:
                _check_cancelled(cancel)
                file_id = connection.execute(
                    """INSERT INTO semantic_files
                       (path, content_hash, model, digest, dimensions, format) VALUES (?, ?, ?, ?, ?, ?)
                       ON CONFLICT DO NOTHING RETURNING id""",
                    (path, digest, *key),
                ).fetchone()
                if file_id:
                    connection.executemany(
                        "INSERT INTO semantic_passages VALUES (?, ?, ?, ?, ?)",
                        ((file_id["id"], *passage) for passage in encoded[path]),
                    )
            _check_cancelled(cancel)

    def _available_model(self, snapshot_id: str) -> OllamaEmbedder | None:
        with self.store._connection() as connection:
            indexed = connection.execute(
                "SELECT model, digest, dimensions FROM semantic_snapshots WHERE snapshot_id = ? AND format = ?",
                (snapshot_id, INDEX_FORMAT),
            ).fetchone()
        if indexed is None:
            return None
        model = self._resolve(indexed["model"])
        if model and (model.name, model.digest, model.dimensions) == tuple(indexed):
            return model
        return None

    def index_wiki(self, snapshot_id: str, pages: list[dict], cancel: Event) -> None:
        """Index article language as a lookup cue for its frozen source citations."""
        _check_cancelled(cancel)
        model = self._available_model(snapshot_id)
        if not model:
            return
        passages = list(_wiki_passages(pages))
        vectors = []
        try:
            for start in range(0, len(passages), BATCH_SIZE):
                _check_cancelled(cancel)
                vectors.extend(model.embed([text for _, text, _ in passages[start:start + BATCH_SIZE]]))
            rows = []
            for position, ((kind, _, refs), vector) in enumerate(zip(passages, vectors, strict=True)):
                encoded, norm = _quantize(vector)
                rows.append((snapshot_id, position, kind, model.name, model.digest, model.dimensions, INDEX_FORMAT,
                             json.dumps(refs, ensure_ascii=False), encoded.tobytes(), norm))
        except EmbeddingError:
            logger.warning("Ollama could not index Wiki citations for snapshot %s", snapshot_id)
            return
        with self.store._connection() as connection:
            _check_cancelled(cancel)
            connection.execute("DELETE FROM semantic_wiki_cues WHERE snapshot_id = ?", (snapshot_id,))
            connection.executemany("INSERT INTO semantic_wiki_cues VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
            _check_cancelled(cancel)

    def _indexed_passages(self, snapshot_id: str, model: OllamaEmbedder) -> list[_Passage]:
        with self.store._connection() as connection:
            mirrors = generated_mirrors({
                row["path"] for row in connection.execute("SELECT path FROM sources WHERE snapshot_id = ?", (snapshot_id,))
            })
            rows = connection.execute(
                """SELECT s.path, p.start_line, p.end_line, p.vector, p.norm
                   FROM sources s JOIN semantic_files sf ON sf.path = s.path AND sf.content_hash = s.content_hash
                   JOIN semantic_passages p ON p.file_id = sf.id
                   WHERE s.snapshot_id = ? AND (sf.model, sf.digest, sf.dimensions, sf.format) = (?, ?, ?, ?)
                   ORDER BY s.path, p.start_line""",
                (snapshot_id, model.name, model.digest, model.dimensions, INDEX_FORMAT),
            ).fetchall()
        return [
            _Passage(row["path"], row["start_line"], row["end_line"], array("b", row["vector"]), row["norm"])
            for row in rows if row["path"] not in mirrors and len(row["vector"]) == model.dimensions and row["norm"] > 0
        ]

    def _read_lines(self, snapshot_id: str, paths: set[str], cancel: Event | None = None) -> dict[str, list[str]]:
        sources = {}
        with self.store._connection() as connection:
            for path in paths:
                if cancel:
                    _check_cancelled(cancel)
                source = connection.execute(
                    """SELECT c.data FROM sources s JOIN contents c ON c.hash = s.content_hash
                       WHERE s.snapshot_id = ? AND s.path = ?""",
                    (snapshot_id, path),
                ).fetchone()
                sources[path] = _source_text(source["data"]).split("\n")
        return sources

    def _cited_passages(
        self, snapshot_id: str, model: OllamaEmbedder, vector: Sequence[float], passages: list[_Passage],
    ) -> list[tuple[float, _Passage]]:
        with self.store._connection() as connection:
            notes = connection.execute(
                """SELECT kind, citations, vector, norm FROM semantic_wiki_cues
                   WHERE snapshot_id = ? AND (model, digest, dimensions, format) = (?, ?, ?, ?)
                   ORDER BY position""", (snapshot_id, model.name, model.digest, model.dimensions, INDEX_FORMAT),
            ).fetchall()
        if not notes:
            return []
        query, norm = _quantize(vector)
        by_kind = defaultdict(list)
        for row in notes:
            if len(row["vector"]) != model.dimensions or row["norm"] <= 0:
                continue
            note = _Passage("", 0, 0, array("b", row["vector"]), row["norm"])
            score = _score(query, norm, note)
            if score >= MIN_EVIDENCE_SCORE:
                by_kind[row["kind"]].append((score, row["citations"]))
        by_path = defaultdict(list)
        for passage in passages:
            by_path[passage.path].append(passage)
        guided = {}
        for kind, scored in by_kind.items():
            # A flow step cites a specific action. A section can cite several broader concerns.
            weight = 0.32 if kind == "section" and by_kind.get("flow") else 0.70
            for score, citations in nlargest(WIKI_CUES, scored, key=lambda entry: entry[0]):
                for path, first, last in json.loads(citations):
                    for passage in by_path.get(path, ()):
                        shared = min(last, passage.last) - max(first, passage.first) + 1
                        if shared <= 0:
                            continue
                        chunk_overlap = shared / (passage.last - passage.first + 1)
                        citation_overlap = shared / (last - first + 1)
                        # A short, precise citation can be fully contained in a larger code passage.
                        coverage = sqrt(max(chunk_overlap, 0.25 * citation_overlap))
                        key = path, passage.first
                        bonus = weight * score * coverage
                        if key not in guided or bonus > guided[key][0]:
                            guided[key] = bonus, passage
        return [
            (score, passage) for bonus, passage in guided.values()
            if (score := _score(query, norm, passage) + bonus) >= MIN_SEARCH_SCORE
        ]

    def search_code(self, snapshot_id: str, query: str, limit: int = 12) -> list[dict]:
        limit = min(limit, MAX_RESULTS)
        query = query.strip()
        exact = self.store.search_code(snapshot_id, query, limit)
        if len(exact) >= limit or not query or (exact and EXACT_QUERY.fullmatch(query)):
            return exact
        model = self._available_model(snapshot_id)
        if not model:
            return exact
        try:
            vector, = model.embed([query], query=True)
            passages = self._indexed_passages(snapshot_id, model)
            pool = _nearest(passages, vector, limit * 12, MIN_SEARCH_SCORE)
            pool += self._cited_passages(snapshot_id, model, vector, passages)
        except EmbeddingError:
            return exact
        sources = self._read_lines(snapshot_id, {passage.path for _, passage in pool})
        terms = _search_terms(query)
        weighted: dict[tuple[str, int, int], tuple[float, _Passage]] = {}
        for score, passage in pool:
            if any(match["path"] == passage.path and passage.first <= match["match_line"] <= passage.last for match in exact):
                continue
            path_matches = terms & _search_terms(passage.path)
            snippet_matches = terms & _search_terms(_passage_text(passage, sources[passage.path]))
            overlap = (len(snippet_matches) + len(path_matches) * 0.5) / max(1, len(terms))
            score += 0.14 * overlap
            key = (passage.path, passage.first, passage.last)
            if key not in weighted or score > weighted[key][0]:
                weighted[key] = score, passage
        # Libraries can put most of their implementation in one file.
        # Keep distinct ranges from that file when there are few alternative sources.
        counts = Counter(passage.path for passage in passages)
        shares = {path: count / len(passages) for path, count in counts.items()}
        candidates = _diversify(list(weighted.values()), limit - len(exact), share_by_path=shares)
        for passage in candidates:
            first, last = passage.first, passage.last
            exact.append({
                "snapshot_id": snapshot_id, "path": passage.path, "start_line": first, "end_line": last,
                "match_line": first, "text": _passage_text(passage, sources[passage.path]),
                "url": _source_url(snapshot_id, passage.path, first), "match_type": "semantic",
            })
        return exact

    def wiki_evidence(
        self, snapshot_id: str, questions: list[str], scopes: list[set[str]], cancel: Event,
    ) -> list[list[EvidenceSpan]]:
        _check_cancelled(cancel)
        model = self._available_model(snapshot_id)
        if not model:
            return [[] for _ in questions]
        passages = defaultdict(list)
        for passage in self._indexed_passages(snapshot_id, model):
            passages[passage.path].append(passage)
        try:
            vectors = []
            for start in range(0, len(questions), BATCH_SIZE):
                _check_cancelled(cancel)
                vectors.extend(model.embed(questions[start:start + BATCH_SIZE], query=True))
            ranked = []
            for scope, vector in zip(scopes, vectors, strict=True):
                _check_cancelled(cancel)
                candidates = (passage for path in sorted(scope) for passage in passages.get(path, ()))
                ranked.append(_diversify(_nearest(candidates, vector, MAX_WIKI_CANDIDATES * 5, MIN_EVIDENCE_SCORE),
                                         MAX_WIKI_CANDIDATES))
        except EmbeddingError:
            return [[] for _ in questions]

        paths = {passage.path for matches in ranked for passage in matches}
        sources = self._read_lines(snapshot_id, paths, cancel)
        return [
            [_numbered(passage, sources[passage.path]) for passage in matches]
            for matches in ranked
        ]


def _passage_text(passage: _Passage, lines: list[str]) -> str:
    return "\n".join(line.removesuffix("\r")[:MAX_LINE_CHARS] for line in lines[passage.first - 1:passage.last])


def _numbered(passage: _Passage, lines: list[str]) -> EvidenceSpan:
    parts = []
    for index in range(passage.first, passage.last + 1):
        line = lines[index - 1].removesuffix("\r")
        suffix = "…" if len(line) > MAX_LINE_CHARS else ""
        parts.append(f"{index} | {line[:MAX_LINE_CHARS]}{suffix}")
    return passage.path, passage.first, passage.last, "\n".join(parts)
