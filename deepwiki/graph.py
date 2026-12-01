from __future__ import annotations

import posixpath
import re
from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import islice
from pathlib import PurePosixPath

from tree_sitter import Language, Node, Parser
from tree_sitter_typescript import language_tsx, language_typescript

TYPESCRIPT_EXTENSIONS = (".ts", ".tsx", ".mts", ".cts")
JAVASCRIPT_EXTENSIONS = (".js", ".jsx", ".mjs", ".cjs")
SOURCE_EXTENSIONS = TYPESCRIPT_EXTENSIONS + JAVASCRIPT_EXTENSIONS
EXTENSION_SUBSTITUTIONS = {
    ".js": (".ts", ".tsx"),
    ".jsx": (".tsx",),
    ".mjs": (".mts",),
    ".cjs": (".cts",),
}
DECLARATIONS = {
    "abstract_class_declaration",
    "class_declaration",
    "enum_declaration",
    "function_declaration",
    "generator_function_declaration",
    "interface_declaration",
    "internal_module",
    "method_definition",
    "type_alias_declaration",
    "variable_declarator",
}
SYMBOL_TYPES = {"identifier", "property_identifier", "type_identifier"}
EVENT_PRODUCERS = {"dispatch", "emit", "publish"}
EVENT_CONSUMERS = {"listen", "on", "once", "subscribe"}
EVENT_NAME = re.compile(r"[\w.$:-]{2,100}")


@dataclass(frozen=True)
class EventUse:
    path: str
    is_producer: bool


@dataclass(frozen=True)
class SourceGraph:
    imports: list[tuple[str, str]]
    symbols: dict[str, list[tuple[str, int]]]
    anchors: dict[str, list[int]]
    events: dict[str, list[EventUse]]


def _walk(root: Node) -> Iterator[Node]:
    pending = [root]
    while pending:
        node = pending.pop()
        yield node
        pending.extend(reversed(node.named_children))


def _node_text(node: Node) -> str:
    return (node.text or b"").decode("utf-8")


def _string_literal(node: Node | None) -> str | None:
    if node is None or node.type != "string":
        return None
    literal = _node_text(node)
    if len(literal) >= 2 and literal[0] == literal[-1] and literal[0] in {"'", '"'}:
        return literal[1:-1]
    return None


def _static_import(node: Node) -> str | None:
    source = node.child_by_field_name("source")
    if source is None and node.type == "import_statement":
        for child in node.named_children:
            if child.type == "import_require_clause":
                source = child.child_by_field_name("source")
                break
    return _string_literal(source)


def _resolve_import(path: str, specifier: str, files: dict[str, str]) -> str | None:
    if not specifier.startswith(("./", "../")) and specifier not in {".", ".."}:
        return None
    target = posixpath.normpath(posixpath.join(posixpath.dirname(path), specifier))
    stem, extension = posixpath.splitext(target)
    candidates = [stem + value for value in EXTENSION_SUBSTITUTIONS.get(extension, ())]
    candidates.append(target)
    if extension not in SOURCE_EXTENSIONS:
        candidates.extend(target + value for value in (*SOURCE_EXTENSIONS, ".json"))
    candidates.extend(posixpath.normpath(f"{target}/index{value}") for value in SOURCE_EXTENSIONS)
    return next((candidate for candidate in candidates if candidate in files), None)


def _event_name(argument: Node) -> str | None:
    if argument.type == "new_expression":
        argument = argument.child_by_field_name("constructor") or argument
    if argument.type in SYMBOL_TYPES or argument.type == "member_expression":
        name = _node_text(argument)
    else:
        name = _string_literal(argument) or ""
    if EVENT_NAME.fullmatch(name):
        return name
    return None


def analyze_sources(files: dict[str, str], check_cancel: Callable[[], None]) -> SourceGraph:
    typescript = Parser(Language(language_typescript()))
    tsx = Parser(Language(language_tsx()))
    imports: set[tuple[str, str]] = set()
    symbols: dict[str, list[tuple[str, int]]] = {}
    anchors: dict[str, list[int]] = {}
    events: dict[str, list[EventUse]] = defaultdict(list)

    for path, source in sorted(files.items()):
        check_cancel()
        extension = PurePosixPath(path).suffix
        if extension not in SOURCE_EXTENSIONS:
            continue
        parser = tsx if extension in (".tsx", ".jsx", ".js") else typescript
        root = parser.parse(source.encode("utf-8")).root_node
        entries, declarations, event_lines = _analyze_file(root, path, files, imports, events, check_cancel)
        if entries:
            symbols[path] = sorted(entries, key=lambda entry: (entry[1], entry[0]))
        anchors[path] = list(dict.fromkeys(event_lines + declarations))

    return SourceGraph(sorted(imports), symbols, anchors, dict(events))


def _analyze_file(
    root: Node,
    path: str,
    files: dict[str, str],
    imports: set[tuple[str, str]],
    events: dict[str, list[EventUse]],
    check_cancel: Callable[[], None],
) -> tuple[set[tuple[str, int]], list[int], list[int]]:
    symbols: set[tuple[str, int]] = set()
    core_declarations: list[int] = []
    declarations: list[int] = []
    event_lines: list[int] = []

    nodes = _walk(root)
    # Check regularly for cancellation even when a single file has a large AST.
    while batch := list(islice(nodes, 2048)):
        check_cancel()
        for node in batch:
            specifier = None
            if node.type in DECLARATIONS:
                name = node.child_by_field_name("name")
                if name is not None and name.type in SYMBOL_TYPES:
                    line = name.start_point.row + 1
                    symbols.add((_node_text(name), line))
                    is_core = node.type not in {"method_definition", "variable_declarator"}
                    (core_declarations if is_core else declarations).append(line)
            elif node.type in ("import_statement", "export_statement"):
                specifier = _static_import(node)
            elif node.type == "call_expression":
                specifier = _read_call(node, path, events, event_lines, symbols)

            if specifier:
                target = _resolve_import(path, specifier, files)
                if target and target != path:
                    imports.add((path, target))

    return symbols, core_declarations + declarations, event_lines


def _read_call(
    node: Node,
    path: str,
    events: dict[str, list[EventUse]],
    event_lines: list[int],
    symbols: set[tuple[str, int]],
) -> str | None:
    function = node.child_by_field_name("function")
    arguments = node.child_by_field_name("arguments")
    if function is None or arguments is None:
        return None
    property_name = function.child_by_field_name("property") or function
    if property_name.type not in {"identifier", "property_identifier", "import"}:
        return None
    name = _node_text(property_name)
    is_import = name in {"import", "require"} and property_name == function
    if not (is_import or name in EVENT_PRODUCERS or name in EVENT_CONSUMERS):
        return None
    argument = next((child for child in arguments.named_children if child.type != "comment"), None)
    if argument is None:
        return None
    if is_import:
        return _string_literal(argument)
    event = _event_name(argument)
    if event:
        line = argument.start_point.row + 1
        events[event].append(EventUse(path, name in EVENT_PRODUCERS))
        event_lines.append(line)
        symbols.add((event, line))
    return None
