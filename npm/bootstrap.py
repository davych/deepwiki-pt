"""Install the Python CLI in a persistent virtual environment on first use."""

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
import venv


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def _cache_directory() -> Path:
    configured = os.environ.get("XDG_CACHE_HOME")
    if configured and Path(configured).is_absolute():
        return Path(configured) / "deepwiki" / "npx"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "DeepWiki" / "npx"
    return Path.home() / ".cache" / "deepwiki" / "npx"


def _package_files() -> list[Path]:
    sources = PACKAGE_ROOT / "deepwiki"
    return sorted([
        PACKAGE_ROOT / "pyproject.toml",
        *sources.rglob("*.py"),
        *(path for path in (sources / "assets").iterdir() if path.suffix in {".css", ".html", ".js"}),
    ])


def _runtime_key(files: list[Path]) -> str:
    digest = hashlib.sha256()
    for value in (os.path.realpath(sys.executable), sys.version, sysconfig.get_platform()):
        digest.update(value.encode())
        digest.update(b"\0")
    for source in [Path(__file__), *files]:
        digest.update(os.fsencode(source.relative_to(PACKAGE_ROOT)))
        digest.update(b"\0")
        digest.update(hashlib.sha256(source.read_bytes()).digest())
    return digest.hexdigest()[:24]


def _install(python: Path, files: list[Path]) -> None:
    print("正在安装 DeepWiki 的 Python 依赖…", file=sys.stderr, flush=True)
    venv.EnvBuilder(with_pip=True, clear=True).create(python.parents[1])
    # Build from a temporary copy so pip can write build metadata outside npm's cache.
    with TemporaryDirectory(prefix="deepwiki-npx-") as directory:
        source_root = Path(directory)
        for source in files:
            target = source_root / source.relative_to(PACKAGE_ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        subprocess.run(
            [python, "-I", "-m", "pip", "install", "--no-input", "--disable-pip-version-check", str(source_root)],
            check=True,
            stdout=sys.stderr,
        )


def _installed_python() -> Path:
    import fcntl

    files = _package_files()
    cache = _cache_directory() / _runtime_key(files)
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    python = cache / "venv" / "bin" / "python"
    ready = cache / "ready"
    with (cache / "install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not ready.is_file() or not os.access(python, os.X_OK):
            ready.unlink(missing_ok=True)
            _install(python, files)
            ready.touch()
    return python


def main() -> int:
    if sys.platform not in {"darwin", "linux"}:
        print("DeepWiki 支持 macOS 和 Linux。", file=sys.stderr)
        return 1
    try:
        python = _installed_python()
        os.execv(python, [str(python), "-I", "-m", "deepwiki", *sys.argv[1:]])
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"DeepWiki 初始化 Python 环境失败：{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
