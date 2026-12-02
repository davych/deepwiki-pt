import logging
import sqlite3
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from threading import Event, Lock, Thread
from uuid import uuid4

from .project import MachineSettings, Project, ProjectError
from .provider import CodexProvider, ProviderError
from .scan import ScanError, capture_project
from .semantic import SemanticIndex
from .storage import StorageError, Store
from .wiki import SemanticEvidence, WikiError, WikiProvider, build_wiki


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SyncStatus:
    state: str = "idle"
    stage: str | None = None
    completed: int = 0
    total: int = 0
    error: str | None = None
    error_category: str | None = None
    snapshot_id: str | None = None
    file_count: int | None = None
    skipped: list[dict[str, str]] = field(default_factory=list)


class Sync:
    def __init__(
        self, project: Project, store: Store, provider_factory=None, *, semantic: SemanticIndex | None = None,
    ) -> None:
        self.project = project
        self.store = store
        self._provider_factory = provider_factory or CodexProvider
        self._semantic = semantic
        self._lock = Lock()
        self._status = SyncStatus()
        self._thread: Thread | None = None
        self._cancellation = Event()
        self._shutting_down = False

    def start(self) -> dict:
        with self._lock:
            if self._shutting_down:
                raise RuntimeError("面板正在关闭。")
            if self._status.state == "running":
                raise RuntimeError("已有一次同步在进行。")
            snapshot_id = uuid4().hex
            self._status = SyncStatus(state="running", stage="scan", snapshot_id=snapshot_id)
            self._cancellation = Event()
            self._thread = Thread(
                target=self._run, args=(snapshot_id, self._cancellation), name="deepwiki-sync", daemon=True,
            )
            self._thread.start()
            return asdict(self._status)

    def status(self) -> dict:
        with self._lock:
            return asdict(self._status)

    def prepare_shutdown(self) -> bool:
        with self._lock:
            if self._status.state == "running":
                return False
            self._shutting_down = True
            return True

    def cancel(self) -> bool:
        with self._lock:
            if self._status.state != "running" or self._status.stage == "publishing":
                return False
            self._cancellation.set()
            return True

    def wait(self, timeout: float | None = None) -> dict:
        with self._lock:
            thread = self._thread
        if thread is not None:
            thread.join(timeout)
        return self.status()

    def _make_provider(self, settings: MachineSettings, task: str) -> WikiProvider:
        llm = settings.for_task(task)
        return self._provider_factory(
            settings.codex_path, llm.model, self.project.run_root, provider=llm.provider, effort=llm.effort,
        )

    def _progress(self, stage: str, completed: int, total: int) -> None:
        with self._lock:
            self._status = replace(self._status, stage=stage, completed=completed, total=total)

    def _run(self, snapshot_id: str, cancel: Event) -> None:
        try:
            config = self.project.load_config()
            capture = capture_project(self.project.root, config, cancel)
            with self._lock:
                self._status = replace(self._status, file_count=len(capture.files), skipped=capture.skipped)
            self.store.stage(snapshot_id, capture.files, capture.skipped, cancel)
            try:
                settings = MachineSettings.load(self.project.data_root)
                evidence = self._index_evidence(snapshot_id, cancel)
                wiki = build_wiki(
                    capture.files, config, self._make_provider(settings, "planning"), self._progress, cancel,
                    writing_provider=self._make_provider(settings, "writing"),
                    semantic_evidence=evidence,
                )
                if self._semantic and evidence:
                    try:
                        self._semantic.index_wiki(snapshot_id, wiki.pages, cancel)
                    except sqlite3.Error:
                        logger.warning("Wiki citations could not be indexed for snapshot %s", snapshot_id)
                with self._lock:
                    if cancel.is_set():
                        raise ScanError("同步已取消。", "cancelled")
                    self._status = replace(self._status, stage="publishing", completed=0, total=1)
                self.store.publish(snapshot_id, wiki, cancel)
            except Exception:
                self._discard(snapshot_id)
                raise
        except (ProjectError, ScanError, WikiError, ProviderError, StorageError) as error:
            self._fail(snapshot_id, error.category, str(error))
        except Exception as error:
            self._fail(snapshot_id, "internal", f"此阶段未能完成（{type(error).__name__}）。")
        else:
            with self._lock:
                self._status = replace(self._status, state="succeeded", completed=1, total=1)

    def _index_evidence(self, snapshot_id: str, cancel: Event) -> SemanticEvidence | None:
        if self._semantic is None:
            return None
        try:
            if self._semantic.build(snapshot_id, cancel, self._progress):
                return partial(self._semantic.wiki_evidence, snapshot_id)
        except sqlite3.Error:
            logger.warning("Semantic index could not be stored for snapshot %s", snapshot_id)
        return None

    def _fail(self, snapshot_id: str, category: str, message: str) -> None:
        with self._lock:
            stage = self._status.stage
            state = "cancelled" if category == "cancelled" else "failed"
            self._status = replace(self._status, state=state, error=message, error_category=category)
        if state == "failed":
            logger.warning("Sync task=%s stage=%s error_category=%s", snapshot_id, stage, category)

    def _discard(self, snapshot_id: str) -> None:
        try:
            self.store.discard(snapshot_id)
        except sqlite3.Error:
            logger.warning("Sync task=%s error_category=discard_staged_snapshot", snapshot_id)
