import json

from deepwiki.graph import analyze_sources
from deepwiki.workspaces import find_workspaces


def test_workspace_entries_and_imports_follow_captured_package_manifests():
    files = {
        "package.json": json.dumps({"workspaces": ["apps/*", "packages/*"]}),
        "apps/admin/package.json": json.dumps({"name": "@example/admin"}),
        "apps/admin/index.html": '<script type="module" src="/src/main.tsx"></script>',
        "apps/admin/src/main.tsx": (
            "import { request } from '@example/request';\n"
            "import { Toaster } from '@example/ui/shadcn';\n"
            "import { Button } from '@example/ui/shadcn/ui/button';\n"
            "import '@example/ui/shadcn/ui/private/debug';\n"
            "import '@example/ui/outside';\n"
            "import 'external-package';\n"
        ),
        "packages/request/package.json": json.dumps({"name": "@example/request", "main": "./src/index.js"}),
        "packages/request/src/index.ts": "export function request() {}",
        "packages/ui/package.json": json.dumps({
            "name": "@example/ui",
            "description": "Shared application components",
            "exports": {
                ".": "./src/index.ts",
                "./shadcn": {"types": "./src/shadcn/index.d.ts", "import": "./src/shadcn/index.js"},
                "./shadcn/ui/*": "./src/shadcn/ui/*.tsx",
                "./shadcn/ui/private/*": None,
                "./outside": "./../request/src/index.ts",
            },
        }),
        "packages/ui/src/index.ts": "export const theme = {};",
        "packages/ui/src/shadcn/index.d.ts": "export declare function Toaster(): void;",
        "packages/ui/src/shadcn/index.ts": "export function Toaster() {}",
        "packages/ui/src/shadcn/ui/button.tsx": "export function Button() { return <button />; }",
        "packages/ui/src/shadcn/ui/private/debug.tsx": "export function Debug() { return <span />; }",
        "packages/ui/fixtures/package.json": json.dumps({"name": "external-package", "main": "fixture.js"}),
        "packages/ui/fixtures/fixture.js": "export const fixture = {};",
    }

    workspaces = find_workspaces(files)
    assert list(workspaces) == ["apps/admin", "packages/request", "packages/ui"]
    app = workspaces["apps/admin"]
    assert (app.name, app.kind, app.entry_points) == ("@example/admin", "application", ("apps/admin/src/main.tsx",))
    request = workspaces["packages/request"]
    assert (request.kind, request.entry_points) == ("library", ("packages/request/src/index.ts",))
    ui = workspaces["packages/ui"]
    assert ui.description == "Shared application components"
    assert ui.entry_points == ("packages/ui/src/index.ts", "packages/ui/src/shadcn/index.ts")

    graph = analyze_sources(files, lambda: None)
    assert graph.imports == [
        ("apps/admin/src/main.tsx", "packages/request/src/index.ts"),
        ("apps/admin/src/main.tsx", "packages/ui/src/shadcn/index.ts"),
        ("apps/admin/src/main.tsx", "packages/ui/src/shadcn/ui/button.tsx"),
    ]


def test_workspace_discovery_ignores_excluded_and_malformed_manifests():
    files = {
        "package.json": json.dumps({"workspaces": {"packages": ["modules/**", "!modules/**/fixtures"]}}),
        "modules/package.json": "invalid JSON",
        "modules/core/runtime/package.json": json.dumps({"name": "runtime"}),
        "modules/core/runtime/index.ts": "export function run() {}",
        "modules/core/fixtures/package.json": json.dumps({"name": "fixtures"}),
        "modules/core/index.ts": "import { run } from 'runtime';",
    }

    assert list(find_workspaces(files)) == ["modules/core/runtime"]
    assert analyze_sources(files, lambda: None).imports == [("modules/core/index.ts", "modules/core/runtime/index.ts")]
    files["package.json"] = "[]"
    assert find_workspaces(files) == {}
    assert analyze_sources(files, lambda: None).imports == []
