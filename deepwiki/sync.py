import logging
import sqlite3
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from threading import Event, Lock, Thread
from uuid import uuid4

from .project import MachineSettings, Project, ProjectConfig, ProjectError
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
    resumable: bool = False
    indexed: bool = False
    saved_pages: int = 0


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
        self._checkpoint: dict | None = None
        pending = store.pending_sync()
        if pending:
            snapshot_id, self._checkpoint = pending
            saved = SyncStatus(**self._checkpoint["status"])
            self._status = replace(
                saved, state="paused" if saved.state == "running" else saved.state,
                snapshot_id=snapshot_id, resumable=True,
            )

    def _is_active(self) -> bool:
        return self._status.state == "running" or (self._thread is not None and self._thread.is_alive())

    def start(self, *, index_only: bool = False) -> dict:
        with self._lock:
            if self._shutting_down:
                raise RuntimeError("面板正在关闭。")
            if self._is_active():
                raise RuntimeError("已有一次同步在进行。")
            snapshot_id = uuid4().hex
            self._status = SyncStatus(state="running", stage="scan", snapshot_id=snapshot_id)
            self._checkpoint = None
            self._cancellation = Event()
            self._thread = Thread(
                target=self._run, args=(snapshot_id, self._cancellation, index_only, False), name="deepwiki-sync", daemon=True,
            )
            self._thread.start()
            return asdict(self._status)

    def resume(self) -> dict:
        with self._lock:
            if self._shutting_down:
                raise RuntimeError("面板正在关闭。")
            if self._is_active():
                raise RuntimeError("已有一次同步在进行。")
            pending = self.store.pending_sync()
            if pending is None:
                raise RuntimeError("没有可继续的同步进度，请先构建索引或开始同步。")
            snapshot_id, self._checkpoint = pending
            self._status = replace(
                SyncStatus(**self._checkpoint["status"]), state="running", snapshot_id=snapshot_id,
                error=None, error_category=None, resumable=True,
            )
            self._cancellation = Event()
            self._thread = Thread(
                target=self._run, args=(snapshot_id, self._cancellation, False, True), name="deepwiki-sync", daemon=True,
            )
            self._thread.start()
            return asdict(self._status)

    def status(self) -> dict:
        with self._lock:
            return asdict(self._status)

    def prepare_shutdown(self) -> bool:
        with self._lock:
            if self._is_active():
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
        self._save_progress()

    def _save_progress(self) -> None:
        with self._lock:
            checkpoint = self._checkpoint
            if checkpoint is None:
                return
            checkpoint["status"] = asdict(self._status)
            snapshot_id = self._status.snapshot_id
        self.store.save_sync_checkpoint(snapshot_id, checkpoint)

    def _save_wiki(self, checkpoint: dict) -> None:
        self._checkpoint["wiki"] = checkpoint
        with self._lock:
            self._status = replace(self._status, saved_pages=len(checkpoint.get("pages", {})))
        self._save_progress()

    def _run(self, snapshot_id: str, cancel: Event, index_only: bool, resumed: bool) -> None:
        try:
            if resumed:
                config = ProjectConfig(**self._checkpoint["config"])
                files = self.store.staged_sources(snapshot_id)
            else:
                config = self.project.load_config()
                capture = capture_project(self.project.root, config, cancel)
                with self._lock:
                    self._status = replace(self._status, file_count=len(capture.files), skipped=capture.skipped)
                checkpoint = {"config": asdict(config), "wiki": {}, "status": self.status()}
                self.store.stage(snapshot_id, capture.files, capture.skipped, cancel, checkpoint=checkpoint)
                self._checkpoint = checkpoint
                files = capture.files
            with self._lock:
                self._status = replace(self._status, resumable=True)
            if self._status.indexed and self._semantic:
                evidence = partial(self._semantic.wiki_evidence, snapshot_id)
            else:
                self._progress("embedding", 0, 0)
                evidence = self._index_evidence(snapshot_id, cancel)
                with self._lock:
                    self._status = replace(self._status, indexed=evidence is not None)
            if cancel.is_set():
                raise ScanError("同步已取消。", "cancelled")
            if index_only:
                with self._lock:
                    self._status = replace(self._status, state="paused")
                self._save_progress()
                return
            settings = MachineSettings.load(self.project.data_root)
            wiki = build_wiki(
                files, config, self._make_provider(settings, "planning"), self._progress, cancel,
                writing_provider=self._make_provider(settings, "writing"), semantic_evidence=evidence,
                checkpoint=self._checkpoint["wiki"], save_checkpoint=self._save_wiki,
            )
            if self._semantic and evidence:
                try:
                    self._semantic.index_wiki(snapshot_id, wiki.pages, cancel)
                except sqlite3.Error:
                    logger.warning("Wiki citations could not be indexed for snapshot %s", snapshot_id)
            with self._lock:
                if cancel.is_set():
                    raise ScanError("同步已取消。", "cancelled")
            self._progress("publishing", 0, 1)
            self.store.publish(snapshot_id, wiki, cancel)
        except (ProjectError, ScanError, WikiError, ProviderError, StorageError) as error:
            self._fail(snapshot_id, error.category, str(error))
        except Exception as error:
            self._fail(snapshot_id, "internal", f"此阶段未能完成（{type(error).__name__}）。")
        else:
            with self._lock:
                self._status = replace(self._status, state="succeeded", completed=1, total=1, resumable=False)
                self._checkpoint = None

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
        previous = None
        if self._checkpoint is None:
            # A failed fresh capture must not hide the draft it was meant to replace.
            try:
                pending = self.store.pending_sync()
                if pending:
                    previous = SyncStatus(**pending[1]["status"])
            except sqlite3.Error:
                logger.warning("Sync task=%s error_category=read_sync_checkpoint", snapshot_id)
        with self._lock:
            stage = self._status.stage
            state = "failed"
            if category == "cancelled":
                state = "cancelled"
            elif category == "context_exceeded":
                state = "paused"
            self._status = replace(self._status, state=state, error=message, error_category=category)
            if previous:
                self._status = replace(
                    self._status, resumable=True, indexed=previous.indexed, saved_pages=previous.saved_pages,
                )
        try:
            self._save_progress()
        except StorageError:
            logger.warning("Sync task=%s error_category=save_sync_checkpoint", snapshot_id)
        if state == "failed":
            logger.warning("Sync task=%s stage=%s error_category=%s", snapshot_id, stage, category)
