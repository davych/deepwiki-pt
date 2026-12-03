import logging
import sys
import textwrap
from threading import Event, Timer
from time import monotonic, sleep

import pytest

from deepwiki import provider as providers
from deepwiki.provider import CodexProvider, ProviderError


RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}
PRIVATE_SOURCE = "private repository contents"
PRIVATE_UPSTREAM = "private upstream response contents"


def _write_cli(executable, script):
    executable.write_text(f"#!{sys.executable}\n{textwrap.dedent(script).strip()}\n", encoding="utf-8")
    executable.chmod(0o700)


@pytest.fixture
def codex(tmp_path, monkeypatch):
    executable = tmp_path / "codex"
    _write_cli(executable, """
        import json
        import os
        from pathlib import Path
        import subprocess
        import sys
        import time

        arguments = sys.argv[1:]
        if arguments == ["--version"]:
            print("codex-cli 0.172.0")
            sys.exit()

        def setting(flag):
            return arguments[arguments.index(flag) + 1]

        assert arguments[0] == "exec" and arguments[-1] == "-"
        assert setting("--model") == "test-model:latest"
        assert "--local-provider" not in arguments and "--oss" not in arguments
        assert setting("--sandbox") == "read-only"
        disabled = [arguments[index + 1] for index, flag in enumerate(arguments) if flag == "--disable"]
        assert {"shell_tool", "multi_agent", "goals", "view_image"} <= set(disabled)
        instructions = next(value for value in arguments if value.startswith("model_instructions_file="))
        assert "Do not use tools." in Path(json.loads(instructions.split("=", 1)[1])).read_text()
        assert Path(setting("--cd")) == Path.cwd()
        assert os.environ["HOME"] == str(Path.cwd())
        assert Path(os.environ["CODEX_HOME"]).name == "auth"
        assert "CODEX_OSS_BASE_URL" not in os.environ
        assert "CODEX_OSS_PORT" not in os.environ
        assert "HTTPS_PROXY" not in os.environ and "OPENAI_API_KEY" not in os.environ
        assert json.loads(Path(setting("--output-schema")).read_text())["type"] == "object"
        prompt = sys.stdin.read()
        assert all(prompt not in argument for argument in arguments)
        print(json.dumps({"type": "turn.started"}), flush=True)
        print(prompt, file=sys.stderr)

        if "synthetic stalled" in prompt:
            time.sleep(6)

        if "spawn descendant" in prompt:
            ready, survived = prompt.splitlines()[-2:]
            subprocess.Popen([
                sys.executable, "-c",
                "from pathlib import Path; import sys, time; "
                "Path(sys.argv[1]).touch(); time.sleep(1); Path(sys.argv[2]).touch()",
                ready, survived,
            ])
            time.sleep(6)

        if "synthetic failed turn" in prompt:
            print(json.dumps({"type": "turn.failed", "error": {"message": prompt}}))
            sys.exit()

        if "synthetic context overflow" in prompt:
            message = "request (4147 tokens) exceeds the available context size (4096 tokens)"
            print(json.dumps({"type": "turn.failed", "error": {"message": message}}))
            sys.exit(1)

        result = '{"answer":"DeepWiki"}'
        if "synthetic malformed" in prompt:
            result = '{"answer":'
        if "synthetic invalid shape" in prompt:
            result = '{"answer":42}'
        Path(setting("--output-last-message")).write_text(result)
        print(json.dumps({"type": "item.completed", "item": {"text": prompt}}))
        if "synthetic unfinished" not in prompt:
            print(json.dumps({"type": "turn.completed"}))
    """)
    monkeypatch.setenv("HTTPS_PROXY", "https://example.invalid")
    monkeypatch.setenv("CODEX_OSS_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("CODEX_OSS_PORT", "9999")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "auth"))

    def model_info(method, path, data=None):
        if (method, path) == ("GET", "/api/tags"):
            return {"models": [{"name": "test-model:latest"}, {"name": "test-model:cloud"}]}
        assert (method, path, data) == ("POST", "/api/show", {"model": "test-model:latest"})
        return {"details": {"family": "test"}}

    monkeypatch.setattr(providers, "_ollama_json", model_info)
    return CodexProvider(str(executable), "test-model:latest", tmp_path / "runs", provider="codex")


def test_discovers_cli_and_probes_actual_generation(codex, tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    discovered = CodexProvider(None, codex.model, codex.run_root, provider="codex")
    assert discovered.discover() == {
        "codex_path": codex.codex_path,
        "version": "0.172.0",
        "model": "test-model:latest",
    }
    assert discovered.local_models() == ["test-model:latest"]
    assert discovered.probe() == {
        "codex_path": codex.codex_path,
        "version": "0.172.0",
        "model": "test-model:latest",
        "available": True,
    }
    assert list(codex.run_root.iterdir()) == []


def test_generated_output_does_not_leak_input_into_logs(codex, caplog, capsys):
    with caplog.at_level(logging.INFO, logger=providers.__name__):
        assert codex.generate(PRIVATE_SOURCE, RESPONSE_SCHEMA) == {"answer": "DeepWiki"}
    assert PRIVATE_SOURCE not in caplog.text + "".join(capsys.readouterr())
    assert "status=completed" in caplog.text
    assert "provider=codex timeout=300s turn_started=True turn_completed=True" in caplog.text
    assert list(codex.run_root.iterdir()) == []


@pytest.mark.parametrize(("input_text", "category"), [
    ("synthetic malformed", "invalid_json"),
    ("synthetic invalid shape", "schema_mismatch"),
    ("synthetic unfinished", "codex_incomplete"),
    ("synthetic failed turn", "codex_interrupted"),
    ("synthetic context overflow", "context_exceeded"),
])
def test_rejects_bad_turns_and_results(codex, input_text, category):
    with pytest.raises(ProviderError) as caught:
        codex.generate(f"{input_text}\n{PRIVATE_SOURCE}", RESPONSE_SCHEMA)
    assert caught.value.category == category
    assert PRIVATE_SOURCE not in str(caught.value)
    assert list(codex.run_root.iterdir()) == []


def _cloud_event_provider(tmp_path, events, exit_code):
    executable = tmp_path / "codex"
    _write_cli(executable, f"""
        import json
        from pathlib import Path
        import sys

        print(sys.stdin.read(), file=sys.stderr)
        for event in {events!r}:
            print(json.dumps(event))
        output = sys.argv[sys.argv.index("--output-last-message") + 1]
        Path(output).write_text(json.dumps({{"answer": "DeepWiki"}}))
        sys.exit({exit_code})
    """)
    return CodexProvider(str(executable), "test-model", tmp_path / "runs", provider="codex")


@pytest.mark.parametrize(("error", "category", "http_status"), [
    ({"status_code": 503}, "codex_temporary", 503),
    ({"message": "unexpected status code 429 Too Many Requests"}, "codex_temporary", 429),
    ({"message": "stream disconnected before completion: connection reset by peer"}, "codex_temporary", None),
    ({"message": "HTTP 401 Unauthorized"}, "codex_auth", 401),
    ({"http_status": 403, "message": "connection reset by peer"}, "codex_auth", 403),
    ({"status": "429", "code": "usage_limit_reached"}, "codex_quota", 429),
    ({"message": "You’ve hit your usage limit."}, "codex_quota", None),
    ({"message": 'unexpected status 404 Not Found: {"error":{"code":"model_not_found"}}'},
     "codex_model_unavailable", 404),
    ({"code": "context_length_exceeded"}, "context_exceeded", None),
    ({}, "codex_interrupted", None),
])
def test_cloud_terminal_error_is_classified_without_exposing_payload(tmp_path, caplog, capsys, error, category, http_status):
    error = {**error, "message": f"{error.get('message', '')}\n{PRIVATE_UPSTREAM}"}
    provider = _cloud_event_provider(tmp_path, [{"type": "turn.started"}, {"type": "turn.failed", "error": error}], 1)
    with caplog.at_level(logging.INFO, logger=providers.__name__), pytest.raises(ProviderError) as caught:
        provider.generate(PRIVATE_SOURCE, RESPONSE_SCHEMA)
    assert caught.value.category == category
    assert caught.value.details.get("http_status") == http_status
    task_id = caught.value.details["task_id"]
    assert task_id[:12] in str(caught.value)
    assert f"task={task_id}" in caplog.text
    assert f"status={category}" in caplog.text
    emitted = caplog.text + "".join(capsys.readouterr()) + str(caught.value) + str(caught.value.details)
    assert PRIVATE_SOURCE not in emitted
    assert PRIVATE_UPSTREAM not in emitted
    assert list(provider.run_root.iterdir()) == []


def test_cloud_unknown_process_exit_before_turn_keeps_generic_diagnosis(tmp_path):
    provider = _cloud_event_provider(tmp_path, [], 2)
    with pytest.raises(ProviderError) as caught:
        provider.generate(PRIVATE_SOURCE, RESPONSE_SCHEMA)
    assert caught.value.category == "codex_execution"
    assert caught.value.details["cli_exit"] == 2


def test_cloud_warning_does_not_override_terminal_status_or_success(tmp_path):
    warning = {"type": "error", "message": "unexpected status 503 Service Unavailable"}
    provider = _cloud_event_provider(tmp_path, [{"type": "turn.started"}, warning, {"type": "turn.completed"}], 0)
    assert provider.generate(PRIVATE_SOURCE, RESPONSE_SCHEMA) == {"answer": "DeepWiki"}

    terminal = {"type": "turn.failed", "error": {"http_status": 401}}
    provider = _cloud_event_provider(tmp_path, [{"type": "turn.started"}, warning, terminal], 1)
    with pytest.raises(ProviderError) as caught:
        provider.generate(PRIVATE_SOURCE, RESPONSE_SCHEMA)
    assert caught.value.category == "codex_auth"
    assert caught.value.details["http_status"] == 401


def test_missing_local_model_stops_before_generation_without_cli_details(codex):
    unavailable = CodexProvider(codex.codex_path, "not-installed", codex.run_root)
    with pytest.raises(ProviderError) as caught:
        unavailable.probe()
    assert caught.value.category == "model_missing"
    assert not caught.value.details


def test_cloud_alias_is_rejected(codex, monkeypatch):
    def model_info(_method, path, _data=None):
        if path == "/api/tags":
            return {"models": [{"name": "test-model:latest"}]}
        return {"remote_model": "remote-model"}

    monkeypatch.setattr(providers, "_ollama_json", model_info)
    local = CodexProvider(codex.codex_path, codex.model, codex.run_root, provider="ollama")
    with pytest.raises(ProviderError) as caught:
        local.generate(PRIVATE_SOURCE, RESPONSE_SCHEMA)
    assert caught.value.category == "cloud_model"
    assert not codex.run_root.exists()


def test_codex_catalog_and_cloud_turn_use_the_cli(tmp_path, monkeypatch):
    executable = tmp_path / "codex"
    auth_home = tmp_path / "existing-auth"
    auth_home.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(auth_home))
    monkeypatch.setenv("OPENAI_API_KEY", "ambient-key-should-not-be-forwarded")
    _write_cli(executable, """
        import json
        import os
        from pathlib import Path
        import sys

        arguments = sys.argv[1:]
        if arguments == ["debug", "models", "--bundled"]:
            assert os.environ["CODEX_HOME"] == str(Path.cwd())
            print(json.dumps({"models": [
                {
                    "slug": "test-cloud",
                    "visibility": "list",
                    "default_reasoning_level": "medium",
                    "supported_reasoning_levels": [{"effort": "medium"}, {"effort": "ultra"}],
                },
                {"slug": "hidden-model", "visibility": "hide"},
            ]}))
            sys.exit()

        assert arguments[0] == "exec"
        assert "--oss" not in arguments and "--local-provider" not in arguments
        assert "--ignore-user-config" in arguments and "--ephemeral" in arguments
        assert arguments[arguments.index("--model") + 1] == "test-cloud"
        assert 'model_reasoning_effort="medium"' in arguments
        assert Path(os.environ["CODEX_HOME"]).name == "existing-auth"
        assert os.environ["HOME"] == str(Path.cwd())
        assert "CODEX_OSS_BASE_URL" not in os.environ and "OPENAI_API_KEY" not in os.environ
        assert "private repository contents" in sys.stdin.read()
        result_path = arguments[arguments.index("--output-last-message") + 1]
        Path(result_path).write_text('{"answer":"DeepWiki"}')
        print(json.dumps({"type": "turn.completed"}))
    """)
    run_root = tmp_path / "runs"
    provider = CodexProvider(str(executable), "test-cloud", run_root, provider="codex", effort="medium")
    assert provider.available_models() == [
        {"name": "test-cloud", "efforts": ["default", "medium"], "default_effort": "medium"},
    ]
    assert provider.generate(PRIVATE_SOURCE, RESPONSE_SCHEMA) == {"answer": "DeepWiki"}
    assert list(run_root.iterdir()) == []


def test_ollama_model_options_reflect_reported_thinking_controls(codex, monkeypatch):
    model_details = {
        "binary:latest": {"thinking": {"values": [False, True], "default": True}},
        "levels:latest": {"thinking": {"values": ["low", "high"], "default": "low"}},
        "unreported:latest": {},
        "remote:latest": {"remote_model": "remote-model"},
    }

    def model_info(_method, path, data=None):
        if path == "/api/tags":
            return {"models": [{"name": name} for name in model_details]}
        return model_details[data["model"]]

    monkeypatch.setattr(providers, "_ollama_json", model_info)
    local = CodexProvider(codex.codex_path, codex.model, codex.run_root, provider="ollama")
    assert local.available_models() == [
        {"name": "binary:latest", "efforts": ["default", "none", "on"], "default_effort": "on"},
        {"name": "levels:latest", "efforts": ["default", "low", "high"], "default_effort": "low"},
        {"name": "unreported:latest", "efforts": ["default"]},
    ]


@pytest.mark.parametrize(("provider", "category"), [("", "provider_selection"), ("codex", "offline_provider")])
def test_unset_provider_or_offline_cloud_fails_before_running_cli(tmp_path, monkeypatch, provider, category):
    monkeypatch.setenv("DEEPWIKI_MACOS_LOOPBACK", "1")
    settings = CodexProvider("/missing/cli", "", tmp_path, provider=provider)
    for call in (settings.available_models, settings.probe, lambda: settings.generate("synthetic", RESPONSE_SCHEMA)):
        with pytest.raises(ProviderError) as caught:
            call()
        assert caught.value.category == category


@pytest.mark.parametrize(("provider", "effort", "expected_timeout"), [
    ("codex", "default", 300),
    ("codex", "high", 300),
    ("codex", "xhigh", 600),
    ("codex", "max", 600),
    ("ollama", "max", 300),
])
def test_generation_timeout_depends_on_provider_and_effort(codex, monkeypatch, provider, effort, expected_timeout):
    settings = CodexProvider(codex.codex_path, codex.model, codex.run_root, provider=provider, effort=effort)
    monkeypatch.delenv("DEEPWIKI_MACOS_LOOPBACK", raising=False)
    monkeypatch.setattr(settings, "_require_model", lambda _cancel: "test-model:latest")
    budgets = []

    def generate(_path, _model, _prompt, _schema, timeout, _cancel):
        budgets.append(timeout)
        return {"answer": "DeepWiki"}

    monkeypatch.setattr(settings, "_generate", generate)
    assert settings.generate("synthetic", RESPONSE_SCHEMA) == {"answer": "DeepWiki"}
    assert settings.probe()["available"] is True
    assert budgets == [expected_timeout, 90]


def test_timeout_stops_a_stalled_cli(codex, monkeypatch, caplog):
    monkeypatch.setattr(providers, "GENERATION_TIMEOUT", 0.3)
    with caplog.at_level(logging.INFO, logger=providers.__name__):
        with pytest.raises(ProviderError, match="0.3 秒") as caught:
            codex.generate("synthetic stalled", RESPONSE_SCHEMA)
    assert caught.value.category == "timeout"
    assert "status=timeout provider=codex timeout=0.3s turn_started=True turn_completed=False" in caplog.text
    assert list(codex.run_root.iterdir()) == []


def test_cancellation_stops_cli_and_its_descendant(codex, tmp_path):
    ready = tmp_path / "descendant-ready"
    survived = tmp_path / "descendant-survived"
    cancel = Event()

    def cancel_when_started():
        deadline = monotonic() + 3
        while not ready.exists() and monotonic() < deadline:
            sleep(0.02)
        cancel.set()

    timer = Timer(0, cancel_when_started)
    timer.start()
    try:
        with pytest.raises(ProviderError) as caught:
            codex.generate(f"spawn descendant\n{ready}\n{survived}", RESPONSE_SCHEMA, cancel=cancel)
        assert caught.value.category == "cancelled"
    finally:
        timer.join()
    assert ready.exists()
    sleep(1.05)
    assert not survived.exists()
    assert list(codex.run_root.iterdir()) == []
