import json
import os
import sqlite3
import stat
import sys
import tomllib
from contextlib import closing
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile


CONFIG_NAME = ".deepwiki.toml"
DATABASE_NAME = "deepwiki.sqlite3"
PORT_START = 42000
PORT_COUNT = 12000
DEFAULT_INCLUDE = (
    "*.ts", "*.tsx", "*.cts", "*.mts", "*.js", "*.jsx", "*.cjs", "*.mjs", "*.vue", "*.svelte",
    "*.py", "*.pyi", "*.go", "*.rs", "*.rb", "*.php", "*.java", "*.kt", "*.kts", "*.cs",
    "*.swift", "*.c", "*.h", "*.cc", "*.cpp", "*.hpp", "*.lua", "*.scala", "*.ex", "*.exs",
    "*.sql", "*.sh", "*.ps1", "*.html", "*.css", "*.scss", "*.json", "*.toml", "*.yaml",
    "*.yml", "*.xml", "*.graphql", "*.proto", "*.md", "*.mdx", "*.rst", "*.txt",
    "Dockerfile", "Makefile", "Gemfile", "Rakefile",
)
DEFAULT_EXCLUDE = (
    "node_modules", "bower_components", ".venv", "venv", "vendor", "Pods", "Carthage",
    "build", "dist", "target", "out", "coverage", "__pycache__", ".cache", ".next", ".nuxt",
    ".output", ".turbo", ".gradle", ".pytest_cache", ".mypy_cache", ".ruff_cache", "*.egg-info",
    "package-lock.json", "pnpm-lock.yaml", "yarn.lock", "bun.lock", "uv.lock", "poetry.lock",
    "Cargo.lock", "composer.lock", "*.min.js", "*.min.css",
)
DEFAULT_MAX_FILE_BYTES = 512 * 1024
LLM_PROVIDERS = ("codex", "ollama")
LLM_EFFORTS = ("default", "none", "minimal", "low", "medium", "high", "xhigh", "max")
LLM_TASKS = ("planning", "writing")


class ProjectError(ValueError):
    category = "configuration"


@dataclass(frozen=True)
class ProjectConfig:
    include: tuple[str, ...]
    exclude: tuple[str, ...]
    max_file_bytes: int
    entry_files: tuple[str, ...]
    modules: dict[str, tuple[str, ...]]
    flows: dict[str, tuple[str, ...]]
    respect_gitignore: bool = True


@dataclass(frozen=True)
class Project:
    root: Path
    data_root: Path
    project_id: str
    port: int

    @classmethod
    def open(cls, root: Path, *, initialize: bool = False, data_root: Path | None = None) -> "Project":
        root = Path(root).expanduser().resolve()
        if not root.is_dir():
            raise ProjectError("项目目录不存在。")

        data_root = (Path(data_root).expanduser() if data_root else _default_data_root()).resolve()
        if data_root.is_relative_to(root):
            raise ProjectError("DeepWiki 数据目录必须位于项目之外。")
        config_path = root / CONFIG_NAME
        if initialize:
            _create_config(config_path)
        if config_path.is_symlink() or not config_path.is_file():
            raise ProjectError(f"请运行 deepwiki init，在项目目录中创建 {CONFIG_NAME}。")

        project_id = sha256(os.fsencode(root)).hexdigest()[:24]
        try:
            data_root.mkdir(parents=True, exist_ok=True, mode=0o700)
            port = _register_project(data_root, root, project_id)
            project = cls(root, data_root, project_id, port)
            project.data_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            return project
        except (OSError, sqlite3.Error):
            raise ProjectError("无法打开 DeepWiki 的本地数据目录。") from None

    @property
    def data_dir(self) -> Path:
        return self.data_root / "projects" / self.project_id

    @property
    def database(self) -> Path:
        return self.root / DATABASE_NAME

    @property
    def legacy_database(self) -> Path:
        return self.data_dir / DATABASE_NAME

    @property
    def run_root(self) -> Path:
        return self.data_root / "runs"

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def load_config(self) -> ProjectConfig:
        try:
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            with os.fdopen(os.open(self.root / CONFIG_NAME, flags), encoding="utf-8") as config:
                if not stat.S_ISREG(os.fstat(config.fileno()).st_mode):
                    raise ProjectError(f"{CONFIG_NAME} 必须是普通文件。")
                values = tomllib.loads(config.read())
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
            raise ProjectError(f"无法读取 {CONFIG_NAME} 中的 TOML 配置。") from None

        scan = _table(values.get("scan", {}), "scan")
        wiki = _table(values.get("wiki", {}), "wiki")
        max_file_bytes = scan.get("max_file_bytes", DEFAULT_MAX_FILE_BYTES)
        if type(max_file_bytes) is not int or max_file_bytes < 1:
            raise ProjectError("scan.max_file_bytes 必须是正整数。")
        respect_gitignore = scan.get("respect_gitignore", True)
        if not isinstance(respect_gitignore, bool):
            raise ProjectError("scan.respect_gitignore 必须是布尔值。")
        return ProjectConfig(
            include=_strings(scan.get("include", list(DEFAULT_INCLUDE)), "scan.include"),
            exclude=_strings(scan.get("exclude", list(DEFAULT_EXCLUDE)), "scan.exclude"),
            max_file_bytes=max_file_bytes,
            entry_files=_paths(wiki.get("entry_files", []), "wiki.entry_files"),
            modules=_topics(wiki.get("modules", {}), "wiki.modules"),
            flows=_topics(wiki.get("flows", {}), "wiki.flows"),
            respect_gitignore=respect_gitignore,
        )


@dataclass(frozen=True)
class LLMSettings:
    provider: str = ""
    model: str = ""
    effort: str = "default"

    def __post_init__(self) -> None:
        if self.provider not in ("", *LLM_PROVIDERS):
            raise ProjectError("请选择 Codex 或 Ollama 作为 Provider。")
        if not isinstance(self.model, str) or len(self.model) > 200 or any(
            char.isspace() or not char.isprintable() for char in self.model
        ):
            raise ProjectError("请输入有效的模型名称。")
        allowed_efforts = (*LLM_EFFORTS, "on") if self.provider == "ollama" else LLM_EFFORTS
        if self.effort not in allowed_efforts:
            raise ProjectError("请选择有效的推理强度。")
        if not self.provider and (self.model or self.effort != "default"):
            raise ProjectError("请先选择 Provider。")
        if not self.model and self.effort != "default":
            raise ProjectError("请先选择模型。")

    @classmethod
    def from_dict(cls, values: object) -> "LLMSettings":
        if not isinstance(values, dict):
            raise ProjectError("每个 Wiki 阶段的模型设置必须是 JSON 对象。")
        return cls(values.get("provider", ""), values.get("model", ""), values.get("effort", "default"))


@dataclass(frozen=True)
class MachineSettings:
    codex_path: str | None = None
    planning: LLMSettings = LLMSettings()
    writing: LLMSettings = LLMSettings()

    def __post_init__(self) -> None:
        if self.codex_path is None:
            return
        if (
            not isinstance(self.codex_path, str)
            or len(self.codex_path) > 4096
            or "\0" in self.codex_path
            or not Path(self.codex_path).is_absolute()
        ):
            raise ProjectError("请填写 Codex 的绝对路径，或留空以使用 PATH。")
        try:
            self.codex_path.encode("utf-8")
        except UnicodeEncodeError:
            raise ProjectError("Codex CLI 路径必须是有效的 UTF-8 文本。") from None

    def for_task(self, task: str) -> LLMSettings:
        if task not in LLM_TASKS:
            raise ProjectError("请选择 Wiki 规划或页面撰写。")
        return getattr(self, task)

    @classmethod
    def from_dict(cls, values: dict) -> "MachineSettings":
        path = values.get("codex_path")
        if isinstance(path, str):
            path = path.strip() or None
        if "model" in values and not any(task in values for task in LLM_TASKS):
            model = values["model"]
            legacy = LLMSettings("ollama", model) if model != "" else LLMSettings()
            return cls(path, legacy, legacy)
        return cls(
            path,
            LLMSettings.from_dict(values.get("planning", {})),
            LLMSettings.from_dict(values.get("writing", {})),
        )

    @classmethod
    def load(cls, data_root: Path) -> "MachineSettings":
        try:
            values = json.loads((data_root / "settings.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            return cls()
        except (ValueError, OSError):
            raise ProjectError("无法读取本机的 DeepWiki 设置。") from None
        if not isinstance(values, dict):
            raise ProjectError("本机的 DeepWiki 设置必须是 JSON 对象。")
        return cls.from_dict(values)

    def save(self, data_root: Path) -> None:
        try:
            data_root.mkdir(parents=True, exist_ok=True, mode=0o700)
            settings = json.dumps(asdict(self)) + "\n"
            _write_text(data_root / "settings.json", settings, keep_existing=False)
        except OSError:
            raise ProjectError("无法保存本机的 DeepWiki 设置。") from None


def _default_data_root() -> Path:
    if data_dir := os.environ.get("DEEPWIKI_DATA_DIR"):
        return Path(data_dir).expanduser()
    if data_home := os.environ.get("XDG_DATA_HOME"):
        return Path(data_home).expanduser() / "deepwiki"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "DeepWiki"
    return Path.home() / ".local" / "share" / "deepwiki"


def _register_project(data_root: Path, root: Path, project_id: str) -> int:
    with closing(sqlite3.connect(data_root / "projects.sqlite3", timeout=15)) as registry, registry:
        registry.execute("BEGIN IMMEDIATE")
        registry.execute("CREATE TABLE IF NOT EXISTS projects (root TEXT PRIMARY KEY, port INTEGER UNIQUE)")
        existing = registry.execute("SELECT port FROM projects WHERE root = ?", (str(root),)).fetchone()
        if existing:
            return existing[0]
        assigned = {row[0] for row in registry.execute("SELECT port FROM projects")}
        start = int(project_id, 16) % PORT_COUNT
        for offset in range(PORT_COUNT):
            port = PORT_START + (start + offset) % PORT_COUNT
            if port not in assigned:
                registry.execute("INSERT INTO projects VALUES (?, ?)", (str(root), port))
                return port
    raise ProjectError("DeepWiki 项目登记中已无空闲的本地端口。")


def _create_config(path: Path) -> None:
    config = "\n".join((
        "# DeepWiki project configuration. Machine settings live outside this project.",
        "[scan]",
        "# Patterns without a slash match the name at any depth. ** can span directories.",
        f"include = {json.dumps(DEFAULT_INCLUDE)}",
        f"exclude = {json.dumps(DEFAULT_EXCLUDE)}",
        f"max_file_bytes = {DEFAULT_MAX_FILE_BYTES}",
        "respect_gitignore = true",
        "",
        "[wiki]",
        "entry_files = []",
        "",
        "[wiki.modules]",
        '# Orders = ["src/orders"]',
        "",
        "[wiki.flows]",
        '# "Cancel order" = ["src/orders", "src/inventory", "tests/orders.test.ts"]',
        "",
    ))
    try:
        _write_text(path, config, keep_existing=True)
    except OSError:
        raise ProjectError(f"无法在项目目录中创建 {CONFIG_NAME}。") from None


def _write_text(path: Path, text: str, *, keep_existing: bool) -> None:
    if keep_existing and (path.exists() or path.is_symlink()):
        return
    temporary = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            temporary.write(text)
        if keep_existing:
            temporary_path.chmod(0o644)
            try:
                path.hardlink_to(temporary_path)
            except FileExistsError:
                return
        else:
            temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _table(value: object, key: str) -> dict:
    if not isinstance(value, dict):
        raise ProjectError(f"{key} 必须是 TOML 表。")
    return value


def _strings(value: object, key: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) and item.strip() for item in value):
        raise ProjectError(f"{key} 必须是非空字符串的数组。")
    return tuple(value)


def _paths(value: object, key: str) -> tuple[str, ...]:
    paths = tuple(PurePosixPath(path) for path in _strings(value, key))
    if any(path.is_absolute() or ".." in path.parts for path in paths):
        raise ProjectError(f"{key} 必须使用相对于项目目录的路径。")
    return tuple(path.as_posix() for path in paths)


def _topics(value: object, key: str) -> dict[str, tuple[str, ...]]:
    return {name: _paths(paths, key) for name, paths in _table(value, key).items()}
