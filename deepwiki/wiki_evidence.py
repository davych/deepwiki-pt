"""Select bounded source excerpts that preserve runtime behavior and its outcomes."""

from dataclasses import dataclass
from pathlib import PurePosixPath
import re

from .graph import SourceGraph


CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
ROUTE = re.compile(r"<(?:Route|Routes)\b|\bcreate(?:Browser|Hash|Memory)Router\s*\(")
ROUTE_ENTRY = re.compile(r"\b(?:path|element|loader|action)\s*[:=]|\b(?:redirect|Navigate|Outlet)\b")
TRANSPORT = re.compile(r"\bresponse\.(?:ok|status|json|headers|body)\b|\benvelope\.(?:data|error)\b|\b(?:credentials|csrf|headers)\b", re.I)
REQUEST_AUTH = re.compile(r"\bcredentials\s*:|\.set\s*\([^)]*csrf|\bredirectToLogin\s*\(", re.I)
OUTCOME = re.compile(r"\b(?:catch|finally)\b|\b(?:toast\.(?:success|error)|on(?:Saved|Success|Error)|set(?:Error|Status))\s*\(")
OPERATION = re.compile(r"\b(?:await|async)\b|\bon(?:Submit|Confirm|Save)\b")
READ_OPERATION = re.compile(r"\b(?:get|fetch|load|list|query|refresh|search)[A-Z][\w$]*\s*\(")
RENDERED_STATE = re.compile(r"<[/a-zA-Z].*\.[\w$]*(?:Status|Message|Error)\b")
SPECIFIC_ACTION = re.compile(r"\bawait\s+(?:upload|enroll|approve|reject|publish)[A-Z][\w$]*\s*\(")
VIEW_PERMISSION = re.compile(r"\bvisible\s*:\s*[^\n]*\.can\(")
INTERACTION = re.compile(r"\bon(?:Click|Select)\s*=\s*\{(?:handle[A-Z]\w*|onRetry|\(\)\s*=>\s*void\s+\w+\()")
CONTROL_STATE = re.compile(r"\b(?:disabled|aria-busy)\s*=|\bstatus\s*=\s*\{[^}]*\.\w*Status\b")
ACTION_PERMISSION = re.compile(r"\bconst\s+can\w*\s*=\s*\w+\.can\(")
GUARDED_CONTROL = re.compile(r"\{can\w+\s*&&[^\n]*\bon(?:Click|Select)\s*=")
MUTATION_WORDS = frozenset({"apply", "check", "checkin", "commit", "complete", "confirm", "create", "delete", "edit", "persist", "preview", "register", "remove", "save", "submit", "update"})
KEY_MUTATIONS = frozenset({"commit", "complete", "confirm", "persist", "preview", "submit"})
MAX_LINE_CHARS = 320


@dataclass(frozen=True)
class _Window:
    start: int
    end: int
    anchor: int
    role: str
    score: int


def _terms(text: str) -> set[str]:
    text = CAMEL_BOUNDARY.sub(" ", text).lower()
    words = set(re.findall(r"[a-z][a-z0-9]{2,}", text))
    for run in re.findall(r"[\u3400-\u9fff]{2,}", text):
        words.update(run[index:index + 2] for index in range(len(run) - 1))
    return words


def _window(line: int, before: int, after: int, count: int, role: str, score: int) -> _Window:
    return _Window(max(0, line - before), min(count - 1, line + after), line, role, score)


def _candidates(
    path: str, lines: list[str], graph: SourceGraph, focus: set[str], kind: str, names: set[str],
) -> list[_Window]:
    count = len(lines)
    route_file = any(ROUTE.search(line) for line in lines)
    transport_file = bool({"client", "transport", "request", "http", "auth"} & _terms(PurePosixPath(path).stem))
    symbols = graph.symbols.get(path, ())
    names_at_line = {number - 1 for name, number in symbols if name in names}
    symbol_lines = {number - 1 for _, number in symbols}
    keywords = focus | MUTATION_WORDS
    indexed = [_terms(line) & keywords for line in lines]
    candidates = [_window(0, 0, 24, count, "entry", 3)]

    for index, line in enumerate(lines):
        words = indexed[index]
        nearby = set().union(*indexed[max(0, index - 3):index + 5])
        match = min(12, len(words & focus) * 2 + len(nearby & focus))
        if index in names_at_line:
            candidates.append(_window(index, 4, 59, count, "named", 40 + match))
        if route_file and (ROUTE.search(line) or ROUTE_ENTRY.search(line)):
            route_weight = 22 if kind in {"architecture", "overview", "module"} else 16
            route_weight += bool(ROUTE.search(line)) * 2
            candidates.append(_window(index, 19, 29, count, "route", route_weight + match))
        if OPERATION.search(line) and words & MUTATION_WORDS:
            priority = 20 + bool(re.search(r"\bawait\b", line)) * 4 + len(words & KEY_MUTATIONS) * 2
            candidates.append(_window(index, 36 if words & KEY_MUTATIONS else 26, 42, count, "mutation", priority + match))
        if OUTCOME.search(line):
            candidates.append(_window(index, 22, 22, count, "outcome", 15 + match))
        request_auth = transport_file and REQUEST_AUTH.search(line)
        if request_auth or TRANSPORT.search(line):
            priority = 44 if request_auth else 23 if transport_file else 13
            candidates.append(_window(index, 24 if request_auth else 13, 32, count, "transport", priority + match))
        if index in symbol_lines and match:
            candidates.append(_window(index, 6, 33, count, "symbol", 6 + match))
    return sorted(candidates, key=lambda window: (-window.score, window.anchor, window.role))


def _additional_windows(lines: list[str], focus: set[str]) -> list[_Window]:
    candidates = []
    for index, line in enumerate(lines):
        score = len(_terms(line) & focus)
        if SPECIFIC_ACTION.search(line):
            candidates.append(_window(index, 18, 25, len(lines), "action", 5 + score))
        query = READ_OPERATION.search(line)
        if query and not line[:query.start()].strip().endswith("function"):
            candidates.append(_window(index, 10, 29, len(lines), "query", 3 + score))
        if RENDERED_STATE.search(line) or VIEW_PERMISSION.search(line):
            handles_fallback = "||" in line or "??" in line or bool(VIEW_PERMISSION.search(line))
            candidates.append(_window(index, 12, 21, len(lines), "state", 4 + score + 3 * handles_fallback))
        if ACTION_PERMISSION.search(line):
            candidates.append(_window(index, 8, 16, len(lines), "permission", 5 + score))
        interaction = INTERACTION.search(line)
        control_state = CONTROL_STATE.search(line)
        if GUARDED_CONTROL.search(line):
            candidates.append(_window(index, 7, 13, len(lines), "control", 18 + score))
        elif interaction or control_state:
            priority = 13 if interaction and control_state else 10 if interaction else 5
            candidates.append(_window(index, 4, 18, len(lines), "control", priority + score))
    return sorted(candidates, key=lambda entry: (-entry.score, entry.anchor))


def _format(lines: list[str], window: _Window, budget: int) -> tuple[int, int, str] | None:
    start, end = window.start, window.end
    numbered = []
    for index in range(start, end + 1):
        line = lines[index].removesuffix("\r")
        marker = "…" if len(line) > MAX_LINE_CHARS else ""
        numbered.append(f"{index + 1} | {line[:MAX_LINE_CHARS]}{marker}")
    length = sum(len(line) + 1 for line in numbered) - 1
    first, last = 0, len(numbered) - 1
    before, after = max(1, window.anchor - start), max(1, end - window.anchor)
    while length > budget and first < last:
        # Tight budgets shrink both sides while preserving the highest-ranked line.
        if (end - window.anchor) * before >= (window.anchor - start) * after and end > window.anchor:
            length -= len(numbered[last]) + 1
            last -= 1
            end -= 1
        else:
            length -= len(numbered[first]) + 1
            first += 1
            start += 1
    if length > budget:
        return None
    return start + 1, end + 1, "\n".join(numbered[first:last + 1])


def select_evidence(
    paths: list[str], files: dict[str, str], graph: SourceGraph, *, kind: str, owned_paths: tuple[str, ...],
    focus: set[str], cloud: bool, compact: bool = False, named_symbols: dict[str, set[str]] | None = None,
) -> list[tuple[str, int, int, str]]:
    """Return ordered, numbered spans from the captured files, within the provider budget."""
    path_limit = (10 if compact else 13) if cloud else (5 if compact else 6)
    total = (28_000 if compact else 46_000) if cloud else (6_000 if compact else 8_000)
    selected = list(dict.fromkeys(path for path in paths if path in files))[:path_limit]
    lines = {path: files[path].split("\n") for path in selected}
    owned = set(owned_paths)
    hints = named_symbols or {}
    evidence = []
    covered = {path: set() for path in selected}
    windows = {path: _candidates(path, lines[path], graph, focus, kind, hints.get(path, set())) for path in selected}

    def append(path: str, candidate: _Window, share: int, *, novel: int = 1) -> bool:
        nonlocal total
        span = _format(lines[path], candidate, min(share, total))
        if span is None:
            return False
        first, last, text = span
        range_lines = set(range(first, last + 1))
        if len(range_lines - covered[path]) < novel:
            return False
        covered[path].update(range_lines)
        evidence.append((path, first, last, text))
        total -= len(text)
        return True

    for index, path in enumerate(selected):
        is_primary = path in owned or index < (4 if cloud else 2)
        share = (3500 if is_primary else 1500) if cloud else (1200 if is_primary else 650)
        whole_limit = (4500 if is_primary else 1800) if cloud else share
        count = len(lines[path])
        if count <= 115 and sum(len(line) + 8 for line in lines[path]) <= whole_limit:
            if append(path, _window(0, 0, count - 1, count, "whole", 0), whole_limit):
                continue
        append(path, windows[path][0], share)

    # Keep an additional disconnected action or outcome for important long files instead of repeating their opening.
    rounds = (2 if compact else 3) if cloud else 1
    extra_paths = [path for path in selected if path in owned or path in hints or path in selected[:4 if cloud else 2]]
    for turn in range(rounds):
        for path in extra_paths:
            if total < 220 or len(evidence) >= (25 if cloud else 9):
                break
            limit = (3000 if turn == 0 else 2400) if cloud else 1150
            for candidate in windows[path]:
                if candidate.anchor + 1 not in covered[path] and append(path, candidate, limit, novel=6):
                    break
    if cloud and not compact and kind in {"feature", "module"}:
        # Behavior outside the main handler often lives in the rendered controls, their permissions, and refresh code.
        total += 18_000
        supplement = {path: _additional_windows(lines[path], focus) for path in selected[:5]}
        for role in ("action", "state", "query", "permission", "control"):
            share = 2800 if role == "control" else 2000
            for path, candidates in supplement.items():
                for candidate in candidates:
                    if candidate.role == role and candidate.anchor + 1 not in covered[path] and append(path, candidate, share, novel=6):
                        break
    return evidence
