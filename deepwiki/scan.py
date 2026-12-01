import errno
import os
import stat
import subprocess
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path
from threading import Event

from .project import DATABASE_NAME, ProjectConfig


PRIVATE_PATTERNS = (
    ".git", ".svn", ".hg", ".deepwiki.toml", ".aws", ".azure", ".ssh", ".gnupg", ".kube", ".docker",
    ".codex", ".env", ".env.*", "*.env", ".envrc", ".netrc", "_netrc", ".npmrc", ".pypirc",
    ".git-credentials", ".htpasswd", "*.pem", "*.key", "*.p12", "*.pfx", "id_rsa*", "id_ed25519*",
    "secrets.*", "credentials.*", "service-account*.json",
    DATABASE_NAME, f"{DATABASE_NAME}-wal", f"{DATABASE_NAME}-shm", f"{DATABASE_NAME}-journal", ".deepwiki-db-*",
)
DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
CHANGED_ERRNOS = {errno.ENOENT, errno.ENOTDIR, errno.ELOOP}


class ScanError(ValueError):
    def __init__(self, message: str, category: str = "capture") -> None:
        super().__init__(message)
        self.category = category


class _SnapshotChanged(Exception):
    pass


@dataclass(frozen=True)
class Capture:
    files: dict[str, str]
    skipped: list[dict[str, str]]


@dataclass
class _Traversal:
    manifest: dict[str, tuple] = field(default_factory=dict)
    files: dict[str, str] = field(default_factory=dict)
    skipped: list[dict[str, str]] = field(default_factory=list)

    def skip(self, path: str, reason: str, detail: str) -> None:
        self.skipped.append({"path": path, "reason": reason, "detail": detail})


@dataclass(frozen=True)
class _GitPaths:
    files: set[str]
    directories: set[str]


def _git_paths(root: Path) -> _GitPaths | None:
    try:
        result = subprocess.run(
            ["git", "-c", "core.fsmonitor=false", "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", "."],
            cwd=root, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=10, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None

    files = {os.fsdecode(raw).rstrip("/") for raw in result.stdout.split(b"\0") if raw}
    directories = set()
    for path in files:
        parent = path.rpartition("/")[0]
        while parent and parent not in directories:
            directories.add(parent)
            parent = parent.rpartition("/")[0]
    return _GitPaths(files, directories)


def capture_project(root: Path, config: ProjectConfig, cancel: Event) -> Capture:
    for _ in range(2):
        try:
            captured = _traverse(root, config, cancel, capture=True)
            verified = _traverse(root, config, cancel, capture=False)
            if captured.manifest == verified.manifest:
                return Capture(captured.files, captured.skipped)
        except _SnapshotChanged:
            continue
    raise ScanError("连续两次扫描都检测到文件变化。请等编辑完成后重试同步。", "changing_files")


def _traverse(root: Path, config: ProjectConfig, cancel: Event, *, capture: bool) -> _Traversal:
    traversal = _Traversal()
    _check_cancelled(cancel)
    git_paths = _git_paths(root) if config.respect_gitignore else None
    try:
        root_fd = os.open(root, DIRECTORY_FLAGS)
    except OSError:
        raise ScanError("无法读取项目目录。") from None
    try:
        traversal.manifest[""] = _identity(os.fstat(root_fd))
        _walk(root_fd, "", config, cancel, traversal, git_paths, capture=capture)
    finally:
        os.close(root_fd)
    return traversal


def _walk(
    directory_fd: int, parent: str, config: ProjectConfig, cancel: Event, traversal: _Traversal,
    git_paths: _GitPaths | None, *, capture: bool,
) -> None:
    _check_cancelled(cancel)
    try:
        with os.scandir(directory_fd) as entries:
            names = sorted(entry.name for entry in entries)
    except OSError:
        if not parent:
            raise ScanError("无法列出项目目录内容。") from None
        traversal.manifest[parent] = ("unreadable_directory",)
        traversal.skip(parent, "read_error", "无法列出目录内容")
        return

    for name in names:
        _check_cancelled(cancel)
        path = f"{parent}/{name}" if parent else name
        if any(fnmatchcase(name.casefold(), pattern) for pattern in PRIVATE_PATTERNS):
            traversal.skip(_display_path(path), "rule", "敏感文件或目录")
            continue
        if _matches_rule(path, config.exclude):
            traversal.skip(_display_path(path), "rule", "扫描配置已排除")
            continue
        if _display_path(path) != path:
            traversal.skip(_display_path(path), "read_error", "文件名不是有效的 UTF-8")
            continue
        if git_paths is not None and path not in git_paths.files and path not in git_paths.directories:
            traversal.skip(path, "rule", "Git 忽略规则已排除")
            continue
        try:
            metadata = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        except OSError as error:
            _raise_if_changed(error)
            traversal.skip(path, "read_error", "无法读取文件属性")
            continue

        if stat.S_ISDIR(metadata.st_mode):
            # Git can list an entire nested checkout as one entry instead of enumerating its files.
            child_git_paths = None if git_paths is not None and path in git_paths.files else git_paths
            _walk_child(directory_fd, name, path, metadata, config, cancel, traversal, child_git_paths, capture=capture)
        elif not stat.S_ISREG(metadata.st_mode):
            traversal.skip(path, "rule", "仅收录普通文件")
        elif not _matches_rule(path, config.include):
            traversal.skip(path, "rule", "未匹配任何收录规则")
        elif metadata.st_size > config.max_file_bytes:
            traversal.skip(path, "size", f"超过 {config.max_file_bytes:,} 字节的上限")
        else:
            fingerprint = _fingerprint(metadata)
            traversal.manifest[path] = fingerprint
            if capture:
                _capture_file(directory_fd, name, path, fingerprint, traversal)


def _walk_child(
    directory_fd: int, name: str, path: str, metadata: os.stat_result, config: ProjectConfig, cancel: Event,
    traversal: _Traversal, git_paths: _GitPaths | None, *, capture: bool,
) -> None:
    try:
        child_fd = os.open(name, DIRECTORY_FLAGS, dir_fd=directory_fd)
    except OSError as error:
        _raise_if_changed(error)
        traversal.manifest[path] = ("unreadable_directory",)
        traversal.skip(path, "read_error", "无法打开目录")
        return

    try:
        identity = _identity(metadata)
        if identity != _identity(os.fstat(child_fd)):
            raise _SnapshotChanged
        traversal.manifest[path] = identity
        _walk(child_fd, path, config, cancel, traversal, git_paths, capture=capture)
    finally:
        os.close(child_fd)


def _capture_file(
    directory_fd: int, name: str, path: str, fingerprint: tuple[int, ...], traversal: _Traversal,
) -> None:
    try:
        with os.fdopen(os.open(name, FILE_FLAGS, dir_fd=directory_fd), "rb") as file:
            before = os.fstat(file.fileno())
            if _fingerprint(before) != fingerprint:
                raise _SnapshotChanged
            raw = file.read(before.st_size + 1)
            if len(raw) != before.st_size or _fingerprint(os.fstat(file.fileno())) != fingerprint:
                raise _SnapshotChanged
    except OSError as error:
        _raise_if_changed(error)
        traversal.skip(path, "read_error", "无法读取文件")
        return

    try:
        if b"\0" in raw:
            traversal.skip(path, "encoding", "二进制文件")
            return
        traversal.files[path] = raw.decode("utf-8")
    except UnicodeDecodeError:
        traversal.skip(path, "encoding", "文件内容不是有效的 UTF-8")


def _identity(metadata: os.stat_result) -> tuple[int, int, int]:
    return metadata.st_dev, metadata.st_ino, metadata.st_mode


def _fingerprint(metadata: os.stat_result) -> tuple[int, ...]:
    return (*_identity(metadata), metadata.st_size, metadata.st_mtime_ns, metadata.st_ctime_ns)


def _raise_if_changed(error: OSError) -> None:
    if error.errno in CHANGED_ERRNOS:
        raise _SnapshotChanged from None


def _check_cancelled(cancel: Event) -> None:
    if cancel.is_set():
        raise ScanError("同步已取消。", "cancelled")


def _display_path(path: str) -> str:
    return path.encode("utf-8", errors="backslashreplace").decode("utf-8")


def _matches_rule(path: str, patterns: tuple[str, ...]) -> bool:
    path_parts = tuple(path.split("/"))
    for pattern in patterns:
        pattern = pattern.removeprefix("./").rstrip("/")
        if "/" not in pattern:
            if fnmatchcase(path_parts[-1], pattern):
                return True
        elif _matches_parts(path_parts, tuple(pattern.split("/"))):
            return True
    return False


def _matches_parts(path: tuple[str, ...], pattern: tuple[str, ...]) -> bool:
    if not pattern:
        return not path
    if pattern[0] == "**":
        return any(_matches_parts(path[offset:], pattern[1:]) for offset in range(len(path) + 1))
    return bool(path and fnmatchcase(path[0], pattern[0]) and _matches_parts(path[1:], pattern[1:]))
