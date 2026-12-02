import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest
from jsonschema import validate

from deepwiki import wiki
from deepwiki.graph import analyze_sources
from deepwiki.project import Project
from deepwiki.provider import ProviderError
from deepwiki.storage import Store
from deepwiki.sync import Sync
from deepwiki.wiki import WikiBuild, WikiError, build_wiki
from deepwiki.wiki_coverage import Topic


SOURCES = {
    "src/portal/routes.ts": "import {save} from './request';\nexport const routes = {save};\n",
    "src/portal/request.ts": "import {allowed} from './access';\nexport function save() { if (allowed()) submit('/records'); }\n",
    "src/portal/access.ts": "export function allowed() { return session.has('records:write'); }\n",
}
SCOPE = tuple(SOURCES)
CONFIG = SimpleNamespace(entry_files=(), modules={}, flows={})


@pytest.fixture
def topics(monkeypatch):
    discovered = [
        Topic("overview", "project", "Project", "Project overview", "How is the portal organized?", "overview", SCOPE, SCOPE),
        Topic("architecture", "project", "Project", "Architecture", "How are the layers connected?", "architecture", SCOPE, SCOPE),
        Topic("save-record", "portal", "Portal", "Save a record", "How does save check access?", "feature", SCOPE, SCOPE),
    ]
    monkeypatch.setattr(wiki, "discover_topics", lambda *_: discovered)
    return discovered


def _labels(request):
    return {"topics": [
        {"page_id": topic["page_id"], "title": f"Labeled {topic['title']}", "question": "Which code implements this topic?"}
        for topic in request["topics"]
    ]}


def _draft(request):
    evidence = {item["path"]: item["id"] for item in request["evidence"]}
    return {
        "page_id": request["page"]["page_id"],
        "summary": "The portal checks write access before submitting the record.",
        "sections": [
            {"heading": "Route entry", "body": "The `routes` export connects the portal entry to `save`.", "evidence_ids": [evidence[SCOPE[0]]]},
            {"heading": "Request handling", "body": "`save` calls `submit('/records')` after the permission check.", "evidence_ids": [evidence[SCOPE[1]]]},
            {"heading": "Write permission", "body": "`allowed` checks `records:write` on the active session.", "evidence_ids": [evidence[SCOPE[2]]]},
        ],
        "related_page_ids": [],
        "flow": [],
    }


class DetailedProvider:
    def __init__(self, *, plan=_labels, write=_draft):
        self.plan = plan
        self.write = write

    def generate(self, prompt, schema, *, cancel=None):
        request = json.loads(prompt)
        response = self.plan(request) if request["task"] == "plan_wiki_topics" else self.write(request)
        validate(response, schema)
        return response


def test_incomplete_group_labels_keep_every_discovered_topic(topics):
    def omit_architecture(request):
        result = _labels(request)
        result["topics"] = [label for label in result["topics"] if label["page_id"] != "architecture"]
        return result

    build = build_wiki(SOURCES, CONFIG, DetailedProvider(plan=omit_architecture), lambda *_: None, Event())

    assert [page["page_id"] for page in build.pages] == [topic.page_id for topic in topics]
    assert [page["title"] for page in build.pages] == ["Project overview", "Architecture", "Labeled Save a record"]
    assert [page["group_id"] for page in build.pages] == ["project", "project", "portal"]
    assert "architecture" in build.pages[0]["related_page_ids"]


@pytest.mark.parametrize("defect", ["thin", "citation"])
def test_detailed_writer_retries_thin_or_invalid_draft(topics, defect):
    revisions = []

    def write(request):
        draft = _draft(request)
        if request["page"]["page_id"] != "save-record":
            return draft
        revisions.append(request.get("revision"))
        if len(revisions) == 1:
            if defect == "thin":
                draft["sections"] = draft["sections"][:1]
            else:
                draft["sections"][0]["evidence_ids"] = ["not-in-evidence"]
        return draft

    build = build_wiki(SOURCES, CONFIG, DetailedProvider(write=write), lambda *_: None, Event())

    assert len(build.pages) == len(topics)
    assert len(revisions) == 2 and revisions[0] is None and revisions[1]
    assert len(build.pages[-1]["sections"]) == 3


@pytest.fixture
def semantic_sources(monkeypatch):
    request_path = SCOPE[1]
    sources = {
        **SOURCES,
        request_path: SOURCES[request_path] + (
            "export const submittedStatus = 'QUEUED';\n"
            "export const failureStatus = 'ERROR';\n"
            "export const shownStatus = 'VISIBLE';\n"
        ) + ("x" * 300 + "\n") * 9,
        "src/unrelated/request.ts": "export const otherStatus = 'IGNORED';\n",
    }

    def span(path, start, end):
        lines = sources[path].split("\n")[start - 1:end]
        return path, start, end, "\n".join(f"{index} | {line}" for index, line in enumerate(lines, start))

    primary = [span(path, 1, 2 if path == request_path else 1) for path in SCOPE]
    monkeypatch.setattr(wiki, "select_evidence", lambda *args, **kwargs: primary)
    return sources, span, primary


def test_semantic_evidence_is_batched_after_labels_and_appends_only_scoped_frozen_spans(topics, semantic_sources):
    sources, span, primary = semantic_sources
    request_path = SCOPE[1]
    unrelated = "src/unrelated/request.ts"
    events = []
    accepted = [span(request_path, 3, 3), span(request_path, 4, 4)]
    stop = Event()

    def plan(request):
        events.append("plan")
        return _labels(request)

    def retrieve(questions, scopes, cancel):
        events.append("semantic")
        assert cancel is stop
        assert questions == [f"Labeled {topic.title}\nWhich code implements this topic?" for topic in topics]
        assert scopes == [set(SCOPE)] * len(topics)
        return [[], [], [
            span(unrelated, 1, 1), span(request_path, 2, 3), (request_path, 5, 5, "5 | invented"),
            span(request_path, 6, 14), *accepted, span(request_path, 5, 5),
        ]]

    def write(request):
        events.append("write")
        actual = [(item["path"], item["start_line"], item["end_line"], item["text"]) for item in request["evidence"]]
        expected = primary + accepted if request["page"]["page_id"] == "save-record" else primary
        assert actual == expected
        return _draft(request)

    build = build_wiki(
        sources, CONFIG, DetailedProvider(plan=plan, write=write), lambda *_: None, stop, semantic_evidence=retrieve,
    )

    assert events == ["plan", "plan", "semantic", "write", "write", "write"]
    assert build.pages[-1]["sections"][1]["evidence"] == [{"path": request_path, "start_line": 4, "end_line": 4}]


@pytest.mark.parametrize("result", ["no matches", "unavailable", "compact retry"])
def test_semantic_evidence_falls_back_to_primary(topics, semantic_sources, result):
    sources, span, primary = semantic_sources
    supplement = span(SCOPE[1], 3, 3)
    feature_attempts = []

    def retrieve(questions, scopes, stop):
        if result == "unavailable":
            raise TimeoutError("Search unavailable")
        return [[], [], [supplement] if result == "compact retry" else []]

    def write(request):
        if request["page"]["page_id"] == "save-record":
            feature_attempts.append([item["text"] for item in request["evidence"]])
            if result == "compact retry" and len(feature_attempts) == 1:
                raise ProviderError("context_exceeded", "Retry with compact source evidence")
        return _draft(request)

    build = build_wiki(sources, CONFIG, DetailedProvider(write=write), lambda *_: None, Event(), semantic_evidence=retrieve)

    primary_texts = [entry[3] for entry in primary]
    expected = [primary_texts + [supplement[3]], primary_texts] if result == "compact retry" else [primary_texts]
    assert feature_attempts == expected
    assert len(build.pages) == len(topics)


@pytest.mark.parametrize("category", ["codex_temporary", "codex_interrupted", "codex_incomplete"])
def test_cloud_writer_retries_only_interrupted_page_without_supplemental_context(
    topics, semantic_sources, monkeypatch, category,
):
    sources, span, primary = semantic_sources
    extra = span(SCOPE[1], 3, 3)
    attempted = {topic.page_id: [] for topic in topics}
    monkeypatch.setattr(wiki, "CODEX_RETRY_DELAY", 0)

    def write(request):
        page_id = request["page"]["page_id"]
        attempted[page_id].append([item["text"] for item in request["evidence"]])
        if page_id == "save-record" and len(attempted[page_id]) == 1:
            raise ProviderError(category, "Writing stopped after the turn began")
        return _draft(request)

    writer = DetailedProvider(write=write)
    writer.provider = "codex"
    build = build_wiki(
        sources, CONFIG, DetailedProvider(), lambda *_: None, Event(), writing_provider=writer,
        semantic_evidence=lambda *_: [[], [], [extra]],
    )

    original = [entry[3] for entry in primary]
    assert attempted == {"overview": [original], "architecture": [original], "save-record": [original + [extra[3]], original]}
    assert [page["page_id"] for page in build.pages] == [topic.page_id for topic in topics]


def test_cloud_writer_does_not_retry_access_failure(topics):
    attempts = []

    def write(request):
        attempts.append(request["page"]["page_id"])
        raise ProviderError("codex_auth", "This account has no access")

    writer = DetailedProvider(write=write)
    writer.provider = "codex"
    with pytest.raises(WikiError) as error:
        wiki._write_detailed_topic(
            topics[0], topics, {"project": topics[:2], "portal": topics[2:]},
            {topic.page_id: {"title": topic.title, "question": topic.question} for topic in topics},
            SOURCES, analyze_sources(SOURCES, lambda: None), {"modules": [], "configured_flows": []}, writer, Event(),
        )
    assert error.value.category == "codex_auth"
    assert attempts == [topics[0].page_id]


def test_cancelled_semantic_lookup_does_not_start_article_writing(topics):
    def retrieve(questions, scopes, cancel):
        cancel.set()
        return [[] for _ in questions]

    def write(request):
        pytest.fail("Cancelled semantic lookup dispatched an article writer")

    with pytest.raises(WikiError) as error:
        build_wiki(SOURCES, CONFIG, DetailedProvider(write=write), lambda *_: None, Event(), semantic_evidence=retrieve)

    assert error.value.category == "cancelled"


def test_feature_evidence_follows_workspace_exports_to_implementation():
    entry = "packages/portal/src/pages/talk/Records.tsx"
    barrel = "packages/request/src/index.ts"
    service = "packages/request/src/talk.ts"
    other = "packages/request/src/holidays.ts"
    sources = {
        "package.json": '{"workspaces":["packages/*"]}',
        "packages/portal/package.json": '{"name":"@app/portal"}',
        "packages/request/package.json": '{"name":"@app/request","main":"./src/index.ts"}',
        entry: "import {listTalkRecords} from '@app/request'; export function Records() { return listTalkRecords(); }",
        barrel: "export {listTalkRecords} from './talk'; export {listHolidays} from './holidays';",
        service: "export function listTalkRecords() { return fetch('/talk/records'); }",
        other: "export function listHolidays() { return fetch('/holidays'); }",
    }
    graph = analyze_sources(sources, lambda: None)
    topic = Topic("talk", "portal", "Portal", "Talk records", "How are records listed?", "feature", (entry, barrel), (entry, barrel))
    context = {"modules": [], "configured_flows": []}
    paths, names = wiki._topic_source_paths(topic, {"source_paths": list(topic.seed_paths)}, sources, graph, context, {"talk", "records"})

    assert service in paths
    assert other not in paths
    assert names[service] == {"listTalkRecords"}


def test_feature_page_must_cite_its_own_implementation():
    topic = Topic("save", "portal", "Portal", "Save", "How does save work?", "feature", SCOPE, SCOPE, (SCOPE[1],))
    sources = {f"E{index}": wiki.Evidence(f"E{index}", path, 1, 1, text) for index, (path, text) in enumerate(SOURCES.items(), 1)}
    plan = {"page_id": topic.page_id, "title": topic.title, "question": topic.question}
    draft = _draft({"page": plan, "evidence": [{"id": item.id, "path": item.path} for item in sources.values()]})
    draft["sections"][1]["evidence_ids"] = ["E1", "E3"]

    with pytest.raises(WikiError, match="自身的实现文件"):
        wiki._detailed_page(plan, draft, [], sources, topic)


def test_parallel_wiki_tasks_preserve_discovered_order():
    second_finished = Event()
    completed = []
    progress = []

    def generate(item, _cancel):
        if item == "first":
            assert second_finished.wait(2)
        completed.append(item)
        if item == "second":
            second_finished.set()
        return item

    articles = ["first", "second", "third"]
    results = wiki._run_wiki_tasks(
        articles, generate, SimpleNamespace(provider="codex"), "writing", lambda *state: progress.append(state), Event(),
    )

    assert completed.index("second") < completed.index("first")
    assert results == articles
    assert progress == [("writing", done, 3) for done in range(4)]


@pytest.mark.parametrize("at_stage_start", [False, True])
def test_parallel_wiki_tasks_cancel_before_provider_dispatch(monkeypatch, at_stage_start):
    class NoDispatch:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            pass

        def submit(self, *_args):
            pytest.fail("Cancelled Wiki task dispatched a model call")

    monkeypatch.setattr(wiki, "ThreadPoolExecutor", NoDispatch)
    cancel = Event()
    if not at_stage_start:
        cancel.set()

    with pytest.raises(WikiError) as error:
        wiki._run_wiki_tasks(
            [1, 2], lambda *_: None, SimpleNamespace(provider="codex"), "writing", lambda *_: cancel.set(), cancel,
        )

    assert error.value.category == "cancelled"


def test_parallel_wiki_tasks_do_not_queue_extra_drafts_after_provider_failure(monkeypatch):
    submitted = []
    second_dispatched = Event()
    sibling_stopped = Event()

    class RecordingExecutor(ThreadPoolExecutor):
        def submit(self, fn, item, stop):
            submitted.append(item)
            return super().submit(fn, item, stop)

    def generate(item, stop):
        if item == 0:
            assert second_dispatched.wait(2)
            raise ProviderError("codex_execution", "The first draft failed")
        second_dispatched.set()
        if stop.wait(2):
            sibling_stopped.set()
        return {}

    monkeypatch.setattr(wiki, "ThreadPoolExecutor", RecordingExecutor)
    monkeypatch.setattr(wiki, "CODEX_CONCURRENT_REQUESTS", 2)

    with pytest.raises(ProviderError, match="first draft failed"):
        wiki._run_wiki_tasks(
            list(range(5)), generate, SimpleNamespace(provider="codex"), "writing", lambda *_: None, Event(),
        )

    assert submitted == [0, 1]
    assert sibling_stopped.is_set()


def test_failed_detailed_article_cannot_publish_a_partial_snapshot(tmp_path, topics):
    root = tmp_path / "repository"
    root.mkdir()
    project = Project.open(root, initialize=True, data_root=tmp_path / "machine")
    for relative_path, source in SOURCES.items():
        path = root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    store = Store(project.database)
    stop = Event()
    store.stage("previous", SOURCES, [], stop)
    store.publish("previous", WikiBuild([], [], [], {}), stop)

    def write(request):
        if request["page"]["page_id"] == "save-record":
            raise ProviderError("codex_execution", "Model failed for the record article")
        return _draft(request)

    provider = DetailedProvider(write=write)
    provider.provider = "codex"
    sync = Sync(project, store, provider_factory=lambda *_, **__: provider)
    running = sync.start()
    result = sync.wait(5)

    assert (result["state"], result["stage"], result["error_category"]) == ("failed", "writing", "codex_execution")
    assert store.published()["snapshot_id"] == "previous"
    with pytest.raises(LookupError):
        store.list_pages(running["snapshot_id"])
