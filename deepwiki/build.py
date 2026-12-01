"""Identify the package files loaded by a panel process."""

from hashlib import sha256
from pathlib import Path


def _build_id(package: Path) -> str:
    assets = package / "assets"
    files = sorted([
        *package.rglob("*.py"),
        *(path for path in assets.iterdir() if path.suffix in {".css", ".html", ".js"}),
    ])
    digest = sha256()
    for path in files:
        if path.is_file():
            digest.update(path.relative_to(package).as_posix().encode("utf-8"))
            digest.update(b"\0")
            digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()[:24]


# Capture once so a running panel keeps its original identity after an editable install changes.
BUILD_ID = _build_id(Path(__file__).resolve().parent)
