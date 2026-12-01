"""Find declared npm workspaces and resolve their captured source files."""

import json
import posixpath
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import PurePosixPath


SOURCE_EXTENSIONS = (".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs")
EXTENSION_SUBSTITUTIONS = {
    ".js": (".ts", ".tsx"),
    ".jsx": (".tsx",),
    ".mjs": (".mts",),
    ".cjs": (".cts",),
}
APPLICATION_ENTRIES = (
    "src/main", "src/App", "src/server", "src/app/page", "app/page", "src/pages/index", "pages/index", "server",
)
PUBLIC_ENTRIES = ("source", "module", "main", "types")


@dataclass(frozen=True)
class Workspace:
    path: str
    name: str
    description: str
    kind: str
    entry_points: tuple[str, ...]
    manifest: dict[str, object]

    def resolve_import(self, subpath: str, files: Mapping[str, str]) -> str | None:
        if "exports" in self.manifest:
            target, wildcard = _export_target(self.manifest["exports"], subpath)
            paths = (value.replace("*", wildcard) for value in _target_paths(target) if value.startswith("./"))
            return next((path for value in paths if (path := _package_path(self.path, value, files))), None)
        if subpath != ".":
            return _package_path(self.path, subpath, files)
        return next(iter(self.entry_points), None)


def resolve_source_path(target: str, files: Mapping[str, str]) -> str | None:
    stem, extension = posixpath.splitext(target)
    candidates = [stem + value for value in EXTENSION_SUBSTITUTIONS.get(extension, ())]
    candidates.append(target)
    if extension not in SOURCE_EXTENSIONS:
        candidates.extend(target + value for value in (*SOURCE_EXTENSIONS, ".json"))
    candidates.extend(posixpath.normpath(f"{target}/index{value}") for value in SOURCE_EXTENSIONS)
    return next((candidate for candidate in candidates if candidate in files), None)


def _manifest(source: str) -> dict[str, object]:
    try:
        values = json.loads(source)
    except (ValueError, RecursionError):
        return {}
    return values if isinstance(values, dict) else {}


def _matches_workspace(path: tuple[str, ...], parts: tuple[str, ...]) -> bool:
    positions = {0}
    for pattern in parts:
        if pattern == "**":
            positions = set(range(min(positions), len(path) + 1))
        else:
            positions = {index + 1 for index in positions if index < len(path) and fnmatchcase(path[index], pattern)}
        if not positions:
            return False
    return len(path) in positions


def _workspace_patterns(root: dict[str, object]) -> list[tuple[bool, tuple[str, ...]]]:
    patterns = root.get("workspaces")
    if isinstance(patterns, dict):
        patterns = patterns.get("packages")
    if not isinstance(patterns, list):
        return []
    parsed = []
    for pattern in patterns:
        if isinstance(pattern, str):
            path = PurePosixPath(pattern.removeprefix("!"))
            if path.parts and not path.is_absolute() and ".." not in path.parts:
                parsed.append((not pattern.startswith("!"), path.parts))
    return parsed


def _package_path(directory: str, target: object, files: Mapping[str, str]) -> str | None:
    if not isinstance(target, str) or not target or "*" in target or "\\" in target:
        return None
    path = PurePosixPath(target)
    if path.is_absolute() or ".." in path.parts or "node_modules" in path.parts:
        return None
    return resolve_source_path(posixpath.join(directory, path.as_posix()), files)


def _target_paths(target: object) -> Iterator[str]:
    pending = [target]
    while pending:
        value = pending.pop()
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict):
            pending.extend(value[name] for name in reversed(value) if name != "types")
        elif isinstance(value, list):
            pending.extend(reversed(value))


def _export_target(exports: object, subpath: str) -> tuple[object, str]:
    if not isinstance(exports, dict) or not any(key.startswith(".") for key in exports):
        return (exports, "") if subpath == "." else (None, "")
    if subpath in exports:
        return exports[subpath], ""

    pattern_matches = []
    for key, value in exports.items():
        if not key.startswith("./") or key.count("*") != 1:
            continue
        prefix, suffix = key.split("*")
        if subpath.startswith(prefix) and subpath.endswith(suffix) and len(subpath) > len(prefix) + len(suffix):
            match = subpath[len(prefix):len(subpath) - len(suffix)]
            pattern_matches.append((len(prefix), len(key), value, match))
    if not pattern_matches:
        return None, ""
    _, _, target, wildcard = max(pattern_matches, key=lambda entry: entry[:2])
    return target, wildcard


def _entry_points(
    directory: str, manifest: dict[str, object], files: Mapping[str, str],
) -> tuple[str, tuple[str, ...]]:
    application = [path for value in APPLICATION_ENTRIES if (path := _package_path(directory, value, files))]
    has_public_entry = any(manifest.get(key) for key in (*PUBLIC_ENTRIES, "exports"))
    if application and (f"{directory}/index.html" in files or not has_public_entry):
        return "application", tuple(dict.fromkeys(application))

    exports = manifest.get("exports")
    main_export, _ = _export_target(exports, ".")
    targets = [*_target_paths(main_export), *(manifest.get(key) for key in PUBLIC_ENTRIES)]
    if isinstance(exports, dict):
        for name, value in exports.items():
            if name.startswith("./") and "*" not in name:
                targets.extend(_target_paths(value))
    entries = [path for value in targets if (path := _package_path(directory, value, files))]
    if entries:
        return "library", tuple(dict.fromkeys(entries))
    defaults = [path for value in ("index", "src/index") if (path := _package_path(directory, value, files))]
    return ("library" if has_public_entry else "package"), tuple(dict.fromkeys(defaults))


def find_workspaces(files: Mapping[str, str]) -> dict[str, Workspace]:
    """Find valid named packages matched by the root package.json workspace globs."""
    patterns = _workspace_patterns(_manifest(files.get("package.json", "")))
    if not patterns:
        return {}

    workspaces = {}
    for path in sorted(files):
        if not path.endswith("/package.json"):
            continue
        directory = posixpath.dirname(path)
        parts = PurePosixPath(directory).parts
        selected = next(
            (included for included, pattern in reversed(patterns) if _matches_workspace(parts, pattern)), False,
        )
        if not selected:
            continue
        manifest = _manifest(files[path])
        name = manifest.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        description = manifest.get("description")
        kind, entries = _entry_points(directory, manifest, files)
        workspaces[directory] = Workspace(
            directory, name, description if isinstance(description, str) else "", kind, entries, manifest,
        )
    return workspaces
