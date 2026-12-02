from deepwiki.graph import analyze_sources
from deepwiki.wiki_evidence import select_evidence


def _unrelated_declarations(label: str) -> str:
    return "".join(
        f"const {label}{index} = {{theme: 'day', label: 'Appearances and notification preferences'}};\n"
        for index in range(210)
    )


def _evidence_by_path(spans):
    by_path = {}
    for path, _, _, text in spans:
        by_path.setdefault(path, []).append(text)
    return {path: "\n".join(parts) for path, parts in by_path.items()}


def test_long_feature_extracts_preview_commit_and_guarded_route_under_budget():
    feature = "packages/portal/src/pages/assignment/Assignment.tsx"
    router = "packages/portal/src/App.tsx"
    files = {
        feature: (
            _unrelated_declarations("beforePreview")
            + "async function previewChanges(input) {\n"
            "  const proposed = await previewStudentChanges(input.id, input.selection);\n"
            "  return <Preview rows={proposed} />;\n"
            "}\n"
            + _unrelated_declarations("betweenActions")
            + "async function submitChanges(input) {\n"
            "  await commitStudentChanges(input.id, input.selection);\n"
            "  clearSelection();\n"
            "}\n"
            + _unrelated_declarations("afterCommit")
        ),
        router: (
            _unrelated_declarations("beforeRoutes")
            + "export function App() {\n"
            "  return <Routes>\n"
            '    <Route path="/portal/assignment" element={<ProtectedRoute action="assign"><Assignment /></ProtectedRoute>} />\n'
            "  </Routes>;\n"
            "}\n"
        ),
    }
    graph = analyze_sources(files, lambda: None)

    spans = select_evidence(
        [feature, router], files, graph, kind="feature", owned_paths=(feature,),
        focus={"assignment", "分配", "预览", "提交"}, cloud=True,
    )

    evidence = _evidence_by_path(spans)
    assert "await previewStudentChanges(input.id, input.selection)" in evidence[feature]
    assert "await commitStudentChanges(input.id, input.selection)" in evidence[feature]
    assert 'path="/portal/assignment" element={<ProtectedRoute action="assign">' in evidence[router]
    assert sum(len(text) for _, _, _, text in spans) <= 46_000


def test_long_transport_extracts_authorization_and_success_unwrap_under_budget():
    client = "packages/request/src/client.ts"
    files = {client: (
        _unrelated_declarations("beforeRequest")
        + "async function send(path, csrfToken) {\n"
        "  const headers = new Headers();\n"
        "  headers.set('X-CSRF-Token', csrfToken);\n"
        "  const response = await fetch(path, { credentials: 'include', headers });\n"
        "  if (response.status === 401) redirectToLogin();\n"
        "  if (!response.ok) throw new ApiError(response.status);\n"
        "  return response.json();\n"
        "}\n"
        + _unrelated_declarations("betweenRequestAndUnwrap")
        + "export async function apiRequest(path) {\n"
        "  const envelope = await send(path, readCsrfToken());\n"
        "  if (!isEnvelope(envelope)) throw new ApiError('INVALID_RESPONSE');\n"
        "  return envelope.data;\n"
        "}\n"
        + _unrelated_declarations("afterUnwrap")
    )}
    graph = analyze_sources(files, lambda: None)

    spans = select_evidence(
        [client], files, graph, kind="feature", owned_paths=(client,),
        focus={"client", "http", "envelope", "请求", "鉴权", "响应"}, cloud=True,
    )

    evidence = _evidence_by_path(spans)[client]
    assert "headers.set('X-CSRF-Token', csrfToken)" in evidence
    assert "response.status === 401) redirectToLogin()" in evidence
    assert "if (!isEnvelope(envelope)) throw" in evidence
    assert "return envelope.data" in evidence
    assert sum(len(text) for _, _, _, text in spans) <= 46_000


def test_long_feature_extracts_permissions_and_the_controls_they_guard():
    training = "packages/portal/src/pages/training/Training.tsx"
    files = {training: (
        _unrelated_declarations("beforePermissions")
        + "const canManageEnrollment = ability.can('enroll', 'InternalTraining');\n"
        + _unrelated_declarations("beforeActions")
        + "async function enroll(record) {\n"
        "  await enrollTraining(record.id);\n"
        "  await loadTrainings();\n"
        "}\n"
        + _unrelated_declarations("beforeControls")
        + "function TrainingActions({ row }) {\n"
        "  return <>\n"
        "    {canManageEnrollment && row.canEnroll && <MenuItem onSelect={() => void enroll(row)}>Enroll</MenuItem>}\n"
        "    {canManageEnrollment && row.canCancel && <MenuItem onSelect={() => void cancel(row)}>Cancel</MenuItem>}\n"
        "  </>;\n"
        "}\n"
    )}
    graph = analyze_sources(files, lambda: None)

    spans = select_evidence(
        [training], files, graph, kind="feature", owned_paths=(training,),
        focus={"training", "enroll"}, cloud=True,
    )

    evidence = _evidence_by_path(spans)[training]
    assert "ability.can('enroll', 'InternalTraining')" in evidence
    assert "await enrollTraining(record.id)" in evidence
    assert "row.canEnroll && <MenuItem onSelect={() => void enroll(row)}" in evidence
    assert "row.canCancel && <MenuItem onSelect={() => void cancel(row)}" in evidence
    assert sum(len(text) for _, _, _, text in spans) <= 64_000
