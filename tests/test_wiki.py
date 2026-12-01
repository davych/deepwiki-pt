import json
from dataclasses import dataclass, field
from threading import Event

import pytest
from jsonschema import validate

from deepwiki.graph import analyze_sources
from deepwiki.wiki import WikiError, build_wiki


@dataclass
class Config:
    entry_files: tuple[str, ...] = ("src/orders/cancel.ts",)
    modules: dict[str, tuple[str, ...]] = field(default_factory=lambda: {"Orders": ("src/orders",)})
    flows: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {"Cancel order": ("src/orders/cancel.ts", "src/inventory", "tests/cancel.test.ts")}
    )


SOURCES = {
    "src/orders/cancel.ts": "\n" * 35 + "export function cancelOrder() { bus.emit('OrderCancelled'); }\r\n",
    "src/inventory/release.ts": "bus.on('OrderCancelled', releaseReservation);\n",
    "tests/cancel.test.ts": "import {cancelOrder} from '../src/orders/cancel.js';\n"
    "test('releases reservation after cancellation', () => cancelOrder());\n",
    "notes.md": "# Business notes\n",
    "tools/unreferenced.py": "def independently_searchable():\n    pass\n",
}


class FakeProvider:
    def __init__(self, defect: str | None = None) -> None:
        self.defect = defect
        self.requests = []

    def generate(self, prompt: str, schema: dict, *, cancel: Event | None = None) -> dict:
        request = json.loads(prompt)
        self.requests.append(request)
        if request["task"] == "plan_wiki":
            result = self.plan(request)
        else:
            result = self.write(request)
        validate(instance=result, schema=schema)
        return result

    def plan(self, request: dict) -> dict:
        order_path = "src/orders/cancel.ts"
        if self.defect == "foreign_path":
            order_path = "src/never-captured.ts"
        term_evidence = next(snippet for snippet in request["evidence"] if "OrderCancelled" in snippet["text"])
        return {
            "pages": [
                {
                    "page_id": "cancel-order",
                    "title": "Cancel an order",
                    "summary": "How cancellation changes stock.",
                    "question": "When do reservations release?",
                    "source_paths": [order_path],
                    "related_page_ids": ["stock"],
                },
                {
                    "page_id": "stock",
                    "title": "Stock reservations",
                    "summary": "What changes an existing reservation.",
                    "question": "How is a reservation released?",
                    "source_paths": ["src/inventory/release.ts"],
                    "related_page_ids": [],
                },
            ],
            "glossary": [
                {
                    "term": "UnsupportedGlossaryTerm" if self.defect == "unsupported_term" else "OrderCancelled",
                    "definition": "The signal that initiates reservation release.",
                    "evidence_ids": [term_evidence["id"]],
                }
            ],
        }

    def write(self, request: dict) -> dict:
        page = request["page"]
        evidence_ids = [snippet["id"] for snippet in request["evidence"]]
        if self.defect == "foreign_evidence":
            evidence_ids = ["E999"]
        return {
            "page_id": page["page_id"],
            "summary": "Cancellation emits an event consumed by inventory.",
            "sections": [
                {
                    "heading": "Implementation",
                    "body": "Cancelling an order emits the event. The inventory listener releases the reservation.",
                    "evidence_ids": evidence_ids,
                }
            ],
            "related_page_ids": ["vanished"] if self.defect == "foreign_page" else page["related_page_ids"],
        }


def test_tree_sitter_extracts_local_imports_and_declarations() -> None:
    sources = {
        "entry.tsx": "export { run } from './flow/index.js';\n"
        "import model = require('./model.mjs');\n"
        "const load = () => import('./reader');\n"
        "require('./legacy.cjs');\n"
        "import { external } from 'external-package';\n"
        "export function App() { return <div /> }\n",
        "flow/index.ts": "export const run = 1;",
        "model.mts": "export interface Model {}",
        "reader/index.ts": "export const read = 1;",
        "legacy.cts": "export const version = 1;",
        "external-package.ts": "export const external = 1;",
        "main.rb": "puts 'ok'",
    }
    graph = analyze_sources(sources, lambda: None)
    assert graph.imports == [
        ("entry.tsx", "flow/index.ts"),
        ("entry.tsx", "legacy.cts"),
        ("entry.tsx", "model.mts"),
        ("entry.tsx", "reader/index.ts"),
    ]
    assert ("App", 6) in graph.symbols["entry.tsx"]
    assert graph.symbols["model.mts"] == [("Model", 1)]
    assert "main.rb" not in graph.symbols


def test_build_uses_cross_module_flow_evidence_from_the_frozen_files() -> None:
    provider = FakeProvider()
    progress = []
    result = build_wiki(SOURCES, Config(), provider, lambda *update: progress.append(update), Event())

    planning, writing, _ = provider.requests
    assert planning["entry_files"] == ["src/orders/cancel.ts"]
    assert planning["events"] == [
        {
            "name": "OrderCancelled",
            "producers": ["src/orders/cancel.ts"],
            "consumers": ["src/inventory/release.ts"],
        }
    ]
    assert planning["configured_flows"][0]["name"] == "Cancel order"
    assert len(writing["directory"]) == 2
    assert writing["glossary"][0]["term"] == "OrderCancelled"
    evidence = result.pages[0]["sections"][0]["evidence"]
    assert {reference["path"] for reference in evidence} == {
        "src/orders/cancel.ts",
        "src/inventory/release.ts",
        "tests/cancel.test.ts",
    }
    assert evidence[0]["start_line"] <= 36 <= evidence[0]["end_line"]
    assert result.pages[0]["related_page_ids"] == ["stock"]
    assert result.pages[0]["summary"] == "Cancellation emits an event consumed by inventory."
    assert result.glossary[0]["evidence"][0] == evidence[0]
    assert ("OrderCancelled", 36) in result.symbols["src/orders/cancel.ts"]
    assert progress[-1] == ("writing", 2, 2)


@pytest.mark.parametrize(
    ("defect", "category"),
    [
        ("foreign_path", "wiki_plan"),
        ("foreign_page", "wiki_reference"),
        ("foreign_evidence", "wiki_reference"),
    ],
)
def test_build_rejects_unknown_paths_pages_and_evidence(defect: str, category: str) -> None:
    provider = FakeProvider(defect)
    with pytest.raises(WikiError) as error:
        build_wiki(SOURCES, Config(), provider, lambda *_: None, Event())
    assert error.value.category == category


def test_build_retains_only_glossary_terms_grounded_in_the_cited_source() -> None:
    provider = FakeProvider("unsupported_term")
    result = build_wiki(SOURCES, Config(), provider, lambda *_: None, Event())
    assert result.glossary == []
    assert all(call["glossary"] == [] for call in provider.requests[1:])


def test_writer_follows_application_code_and_prefers_typescript_source() -> None:
    main = "packages/portal/src/main.tsx"
    routes = "packages/portal/src/routes.ts"
    feature = "packages/portal/src/pages/talk/Completion.tsx"
    compiled_feature = "packages/portal/src/pages/talk/Completion.js"
    sources = {
        "package.json": '{"workspaces":["packages/*"]}',
        "packages/portal/package.json": '{"name":"@app/portal","scripts":{"dev":"vite"}}',
        main: "import './routes';\n",
        routes: "export { Completion } from './pages/talk/Completion';\n",
        feature: "\n" * 84 + "export function Completion() { return '谈话记录提交成功'; }\n",
        compiled_feature: "function Completion(){ return 'compiled'; }\n",
        "packages/shared/package.json": '{"name":"@app/shared","main":"./src/index.ts"}',
        "packages/shared/src/index.ts": "export function request() {}\n",
        ".yarn/sdks/tsc.js": "module.exports = function TypeScriptSdk() {}\n",
        "tools/Completion.js": "function unrelated() {}\n",
    }

    class Provider(FakeProvider):
        def plan(self, request: dict) -> dict:
            return {
                "pages": [{
                    "page_id": "talk-completion", "title": "谈话记录", "summary": "计划摘要",
                    "question": "谈话记录提交成功后会看到什么？", "source_paths": [main],
                    "related_page_ids": [],
                }],
                "glossary": [],
            }

    provider = Provider()
    build_wiki(sources, Config(entry_files=(), modules={}, flows={}), provider, lambda *_: None, Event())
    planning, writing = provider.requests
    assert {module["package"]: module["kind"] for module in planning["modules"]} == {
        "@app/portal": "application", "@app/shared": "library",
    }
    assert {routes, feature, "packages/shared/src/index.ts"} <= {snippet["path"] for snippet in planning["evidence"]}
    assert compiled_feature not in {snippet["path"] for snippet in planning["evidence"] + writing["evidence"]}
    assert any(snippet["path"] == routes for snippet in writing["evidence"])
    assert any(snippet["path"] == feature and "谈话记录提交成功" in snippet["text"] for snippet in writing["evidence"])


def test_build_for_empty_snapshot_and_cancelled_task_skips_generation() -> None:
    provider = FakeProvider()
    result = build_wiki({"blank.md": "\n"}, Config(), provider, lambda *_: None, Event())
    assert result.pages == []
    cancel = Event()
    cancel.set()
    with pytest.raises(WikiError) as error:
        build_wiki(SOURCES, Config(), provider, lambda *_: None, cancel)
    assert error.value.category == "cancelled"
    assert provider.requests == []
