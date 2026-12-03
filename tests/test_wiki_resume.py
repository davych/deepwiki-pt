import json
from threading import Event, get_ident
from types import SimpleNamespace

import pytest
from jsonschema import validate

from deepwiki import wiki
from deepwiki.provider import ProviderError
from deepwiki.wiki_coverage import Topic


SOURCES = {
    "src/main.py": "def run():\n    return load_records()\n",
    "src/data.py": "def load_records():\n    return repository.read()\n",
}
CONFIG = SimpleNamespace(entry_files=(), modules={}, flows={})
PAGE_IDS = ["overview", "architecture"]


class ResumeProvider:
    def __init__(self, *, fail_page=None, fail_group=None):
        self.fail_page = fail_page
        self.fail_group = fail_group
        self.calls = []

    def generate(self, prompt, schema, *, cancel=None):
        request = json.loads(prompt)
        self.calls.append(request)
        if request["task"] == "plan_wiki_topics":
            if request["section"] == self.fail_group:
                raise ProviderError("model_missing", "The planning model is unavailable")
            result = {"topics": [
                {"page_id": topic["page_id"], "title": topic["title"], "question": "How does this code run?"}
                for topic in request["topics"]
            ]}
        elif request["task"] == "plan_wiki":
            result = {"pages": [
                {
                    "page_id": page_id, "title": page_id.title(), "question": "How does this code run?",
                    "summary": "Code entry and record loading.", "source_paths": list(SOURCES),
                    "related_page_ids": [peer for peer in PAGE_IDS if peer != page_id],
                }
                for page_id in PAGE_IDS
            ], "glossary": []}
        else:
            page_id = request["page"]["page_id"]
            if page_id == self.fail_page:
                raise ProviderError("context_exceeded", "Increase Ollama context length")
            result = {
                "page_id": page_id, "summary": "The entry loads records from the repository.",
                "sections": [
                    {"heading": f"Implementation {index}", "body": "The code calls the record loading function.",
                     "evidence_ids": [snippet["id"]]}
                    for index, snippet in enumerate(request["evidence"])
                ],
                "related_page_ids": [],
            }
            if request["task"] == "write_wiki_topic":
                result["flow"] = []
        validate(result, schema)
        return result


def discover(mode, monkeypatch):
    topics = [
        Topic(page_id, page_id, page_id.title(), page_id.title(), "How does this code run?",
              "overview" if page_id == "overview" else "architecture", tuple(SOURCES), tuple(SOURCES))
        for page_id in PAGE_IDS
    ] if mode == "detailed" else []
    monkeypatch.setattr(wiki, "discover_topics", lambda *_: topics)


@pytest.mark.parametrize("mode", ["detailed", "legacy"])
def test_resume_keeps_validated_plans_and_pages_after_later_context_failure(monkeypatch, mode):
    discover(mode, monkeypatch)
    saved = []
    provider = ResumeProvider(fail_page="architecture")
    with pytest.raises((wiki.WikiError, ProviderError)) as caught:
        wiki.build_wiki(
            SOURCES, CONFIG, provider, lambda *_: None, Event(), checkpoint={},
            save_checkpoint=lambda state: saved.append(json.dumps(state)),
        )
    assert caught.value.category == "context_exceeded"
    checkpoint = json.loads(saved[-1])
    assert list(checkpoint["pages"]) == ["overview"]

    resumed = ResumeProvider()
    progress = []
    retrieved = []

    def evidence(questions, scopes, cancel):
        retrieved.extend(questions)
        return [[] for _ in questions]

    build = wiki.build_wiki(
        SOURCES, CONFIG, resumed, lambda *state: progress.append(state), Event(), checkpoint=checkpoint,
        save_checkpoint=lambda state: saved.append(json.dumps(state)), semantic_evidence=evidence,
    )
    assert [page["page_id"] for page in build.pages] == PAGE_IDS
    assert [(call["task"], call["page"]["page_id"]) for call in resumed.calls] == [
        ("write_wiki_topic" if mode == "detailed" else "write_wiki_page", "architecture"),
    ]
    assert len(retrieved) == 1
    assert ("writing", 1, 2) in progress
    assert progress[-1] == ("writing", 2, 2)
    assert build.pages[0] == checkpoint["pages"]["overview"]

    completed = ResumeProvider()
    again = wiki.build_wiki(
        SOURCES, CONFIG, completed, lambda *_: None, Event(), checkpoint=json.loads(saved[-1]),
        semantic_evidence=lambda *_: pytest.fail("Completed pages triggered semantic retrieval"),
    )
    assert again == build
    assert completed.calls == []


def test_resume_keeps_completed_planning_batches(monkeypatch):
    discover("detailed", monkeypatch)
    saved = []
    with pytest.raises(ProviderError, match="planning model"):
        wiki.build_wiki(
            SOURCES, CONFIG, ResumeProvider(fail_group="Architecture"), lambda *_: None, Event(),
            checkpoint={}, save_checkpoint=lambda state: saved.append(json.dumps(state)),
        )
    checkpoint = json.loads(saved[-1])
    assert list(checkpoint["labels"]) == ["overview"]
    assert checkpoint["pages"] == {}
    resumed = ResumeProvider()
    build = wiki.build_wiki(SOURCES, CONFIG, resumed, lambda *_: None, Event(), checkpoint=checkpoint)
    assert [page["page_id"] for page in build.pages] == PAGE_IDS
    planning = [call for call in resumed.calls if call["task"] == "plan_wiki_topics"]
    assert [call["section"] for call in planning] == ["Architecture"]


@pytest.mark.parametrize("mode", ["detailed", "legacy"])
def test_cancel_after_saved_page_can_resume_without_rewriting_it(monkeypatch, mode):
    discover(mode, monkeypatch)
    stop = Event()
    checkpoint = {}

    def cancel_after_first_page(state):
        if "overview" in state["pages"]:
            stop.set()

    with pytest.raises(wiki.WikiError) as caught:
        wiki.build_wiki(
            SOURCES, CONFIG, ResumeProvider(), lambda *_: None, stop,
            checkpoint=checkpoint, save_checkpoint=cancel_after_first_page,
        )
    assert caught.value.category == "cancelled"
    resumed = ResumeProvider()
    build = wiki.build_wiki(SOURCES, CONFIG, resumed, lambda *_: None, Event(), checkpoint=checkpoint)
    assert [page["page_id"] for page in build.pages] == PAGE_IDS
    assert [call["page"]["page_id"] for call in resumed.calls] == ["architecture"]


def test_parallel_failure_saves_successful_siblings_on_the_orchestrating_thread():
    successful = Event()
    recorded = []
    orchestrator = get_ident()

    def generate(item, stop):
        if item == 0:
            assert successful.wait(2)
            raise ProviderError("context_exceeded", "The first page ran out of context")
        successful.set()
        return {"page_id": "completed"}

    def record(index, result):
        assert get_ident() == orchestrator
        recorded.append((index, result))

    with pytest.raises(ProviderError, match="context"):
        wiki._run_wiki_tasks(
            [0, 1], generate, SimpleNamespace(provider="codex"), "writing", lambda *_: None, Event(),
            on_completed=record,
        )
    assert recorded == [(1, {"page_id": "completed"})]
