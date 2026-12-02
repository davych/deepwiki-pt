"""Embed search text using model weights already installed in local Ollama."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import hypot, isfinite
import os
import re

from .provider import ProviderError, _is_cloud, _model_tags, _ollama_json


EMBEDDING_TIMEOUT = 45
EMBEDDING_KEEP_ALIVE = "5m"
MAX_BATCH_SIZE = 32
MAX_TEXT_CHARS = 8_000
MAX_BATCH_CHARS = 128_000
MAX_DIMENSIONS = 8_192
MAX_DISCOVERY_MODELS = 32
QWEN_DIMENSIONS = 256
QWEN_MODEL = "qwen3-embedding"
QWEN_QUERY_PREFIX = (
    "Instruct: Given a question about a software repository, retrieve documentation or source code "
    "in any language that answers the question.\nQuery:"
)
MODEL_DIGEST = re.compile(r"(?:sha256:)?([0-9a-f]{64})", re.IGNORECASE)


class EmbeddingError(RuntimeError):
    """A local embedding failure without passage or model output in its message."""


@dataclass(frozen=True)
class OllamaEmbedder:
    name: str
    digest: str
    dimensions: int
    _qwen_native_dimensions: int | None = None

    def embed(self, texts: Sequence[str], *, query: bool = False) -> list[tuple[float, ...]]:
        if isinstance(texts, str) or len(texts) > MAX_BATCH_SIZE:
            raise EmbeddingError("Invalid embedding batch size.")
        if not texts:
            return []
        if any(not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT_CHARS for text in texts):
            raise EmbeddingError("Invalid embedding input.")
        if sum(len(text) for text in texts) > MAX_BATCH_CHARS:
            raise EmbeddingError("Embedding batch exceeds the input size limit.")

        self._verify_installation()
        is_qwen = self._qwen_native_dimensions is not None
        inputs = [QWEN_QUERY_PREFIX + text for text in texts] if query and is_qwen else list(texts)
        rows = _request_embeddings(self.name, inputs, self.dimensions if is_qwen else None)
        vectors = [self._unit_vector(row) for row in rows]
        self._verify_installation()
        return vectors

    def _verify_installation(self) -> None:
        try:
            current = _model_tags().get(self.name, {})
        except ProviderError:
            raise EmbeddingError("Could not verify the installed embedding model.") from None
        if _is_cloud(self.name, current) or _local_digest(current) != self.digest:
            raise EmbeddingError("The installed embedding model changed or became unavailable.")

    def _unit_vector(self, row: object) -> tuple[float, ...]:
        if not isinstance(row, list) or len(row) not in (self.dimensions, self._qwen_native_dimensions):
            raise EmbeddingError("Ollama returned an embedding with unexpected dimensions.")
        # Older Ollama versions can ignore dimensions. Qwen supports a normalized prefix of its native vector.
        values = row[:self.dimensions]
        if not values or any(type(value) not in (float, int) for value in values):
            raise EmbeddingError("Ollama returned an invalid embedding.")
        scale = max(abs(value) for value in values)
        if not scale:
            raise EmbeddingError("Ollama returned an invalid embedding.")
        try:
            scaled = [value / scale for value in values]
        except OverflowError:
            raise EmbeddingError("Ollama returned an invalid embedding.") from None
        length = hypot(*scaled)
        if not isfinite(length) or not length:
            raise EmbeddingError("Ollama returned an invalid embedding.")
        return tuple(value / length for value in scaled)


def discover_embedder(model: str | None = None) -> OllamaEmbedder | None:
    """Find an installed local embedding model, optionally selecting an exact tag."""
    selected = model if model is not None else os.environ.get("DEEPWIKI_EMBEDDING_MODEL")
    try:
        installed = _model_tags()
    except ProviderError:
        return None

    local_names = [name for name, tags in installed.items() if _local_digest(tags) and not _is_cloud(name, tags)]
    candidates = sorted(local_names, key=_model_preference)[:MAX_DISCOVERY_MODELS]
    if selected and selected.strip():
        name = selected.strip()
        candidates = [name if name in installed else f"{name}:latest"]

    for name in candidates:
        tags = installed.get(name, {})
        digest = _local_digest(tags)
        if not digest or _is_cloud(name, tags):
            continue
        try:
            details = _ollama_json("POST", "/api/show", {"model": name})
        except ProviderError as error:
            if error.category == "ollama_unavailable":
                return None
            continue
        capabilities = details.get("capabilities")
        if _is_cloud(name, details) or not isinstance(capabilities, list) or "embedding" not in capabilities:
            continue
        embedder = _local_embedder(name, digest, details)
        if embedder is not None:
            return embedder
    return None


def _local_embedder(name: str, digest: str, details: dict) -> OllamaEmbedder | None:
    info = details.get("model_info")
    info = info if isinstance(info, dict) else {}
    architecture = info.get("general.architecture")
    native_dimensions = info.get(f"{architecture}.embedding_length") if isinstance(architecture, str) else None
    if type(native_dimensions) is not int:
        try:
            vector = _request_embeddings(name, ["Repository search"])[0]
        except EmbeddingError:
            return None
        native_dimensions = len(vector) if isinstance(vector, list) else 0
    if not 0 < native_dimensions <= MAX_DIMENSIONS:
        return None

    if architecture == "qwen3" and _model_family(name).startswith(QWEN_MODEL):
        return OllamaEmbedder(name, digest, min(native_dimensions, QWEN_DIMENSIONS), native_dimensions)
    return OllamaEmbedder(name, digest, native_dimensions)


def _local_digest(metadata: dict) -> str | None:
    digest = metadata.get("digest")
    match = MODEL_DIGEST.fullmatch(digest) if isinstance(digest, str) else None
    return match[1].lower() if match else None


def _model_family(name: str) -> str:
    return name.rsplit("/", 1)[-1].split(":", 1)[0].lower()


def _model_preference(name: str) -> tuple[bool, bool, bool, str]:
    family = _model_family(name)
    return name != "qwen3-embedding:0.6b", not family.startswith(QWEN_MODEL), "embed" not in family, name


def _request_embeddings(name: str, texts: list[str], dimensions: int | None = None) -> list:
    body = {"model": name, "input": texts, "truncate": True, "keep_alive": EMBEDDING_KEEP_ALIVE}
    if dimensions is not None:
        body["dimensions"] = dimensions
    try:
        response = _ollama_json("POST", "/api/embed", body, timeout=EMBEDDING_TIMEOUT)
    except ProviderError:
        raise EmbeddingError("Ollama could not generate local embeddings.") from None
    rows = response.get("embeddings")
    if not isinstance(rows, list) or len(rows) != len(texts):
        raise EmbeddingError("Ollama returned an unexpected number of embeddings.")
    return rows
