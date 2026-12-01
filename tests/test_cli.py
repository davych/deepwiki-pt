import json
from unittest.mock import MagicMock, Mock

import pytest

from deepwiki import cli
from deepwiki.build import BUILD_ID
from deepwiki.project import Project


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    return Project.open(root, initialize=True, data_root=tmp_path / "data")


def test_init_reuses_panel_for_current_build(project, monkeypatch):
    health = {"project_id": project.project_id, "build_id": BUILD_ID, "can_shutdown": True}
    monkeypatch.setattr(cli, "_running_panel", lambda _: health)
    shutdown = Mock()
    launch = Mock()
    browser = Mock()
    monkeypatch.setattr(cli, "_request_panel_shutdown", shutdown)
    monkeypatch.setattr(cli.subprocess, "Popen", launch)
    monkeypatch.setattr(cli, "_open_panel", browser)

    assert cli._start_panel(project, open_browser=True) == 0
    shutdown.assert_not_called()
    launch.assert_not_called()
    browser.assert_called_once_with(project, True)


def test_init_restarts_old_build_before_opening_same_project(project, monkeypatch):
    health = {"project_id": project.project_id, "build_id": "earlier-build", "can_shutdown": True}
    monkeypatch.setattr(cli, "_running_panel", lambda _: health)
    calls = Mock()
    calls._wait_for_panel.return_value = True
    for method in ("_request_panel_shutdown", "_wait_for_shutdown", "_wait_for_panel", "_open_panel"):
        monkeypatch.setattr(cli, method, getattr(calls, method))
    monkeypatch.setattr(cli.subprocess, "Popen", calls.launch)

    assert cli._start_panel(project, open_browser=True) == 0
    assert [entry[0] for entry in calls.mock_calls] == [
        "_request_panel_shutdown", "_wait_for_shutdown", "launch", "_wait_for_panel", "_open_panel",
    ]
    calls._request_panel_shutdown.assert_called_once_with(project, "earlier-build")
    command = calls.launch.call_args.args[0]
    assert command[-3:] == ["--project", str(project.root), "--no-browser"]
    assert calls.launch.call_args.kwargs["env"]["DEEPWIKI_DATA_DIR"] == str(project.data_root)
    calls._open_panel.assert_called_once_with(project, True)


def test_init_reports_legacy_panel_instead_of_opening_it(project, monkeypatch):
    monkeypatch.setattr(cli, "_running_panel", lambda _: {"project_id": project.project_id})
    shutdown = Mock()
    launch = Mock()
    browser = Mock()
    monkeypatch.setattr(cli, "_request_panel_shutdown", shutdown)
    monkeypatch.setattr(cli.subprocess, "Popen", launch)
    monkeypatch.setattr(cli, "_open_panel", browser)

    with pytest.raises(ValueError, match="停止"):
        cli._start_panel(project, open_browser=True)
    shutdown.assert_not_called()
    launch.assert_not_called()
    browser.assert_not_called()


def test_init_cannot_replace_panel_until_sync_finishes(project, monkeypatch):
    old_build = "earlier-build"
    health = {"project_id": project.project_id, "build_id": old_build, "can_shutdown": True}
    monkeypatch.setattr(cli, "_running_panel", lambda _: health)
    token = "fixture-shutdown-token"
    (project.data_dir / "server.lock").write_text(f"{old_build}\n{token}\n", encoding="utf-8")
    connection = MagicMock()
    response = connection.getresponse.return_value.__enter__.return_value
    response.status = 409
    response.read.return_value = '{"error":"此项目正在同步。"}'.encode()
    monkeypatch.setattr(cli.http.client, "HTTPConnection", Mock(return_value=connection))
    launch = Mock()
    browser = Mock()
    monkeypatch.setattr(cli.subprocess, "Popen", launch)
    monkeypatch.setattr(cli, "_open_panel", browser)

    with pytest.raises(ValueError, match="同步"):
        cli._start_panel(project, open_browser=True)
    request = connection.request.call_args
    assert request.args[:2] == ("POST", "/api/shutdown")
    assert request.kwargs["headers"]["Authorization"] == f"Bearer {token}"
    launch.assert_not_called()
    browser.assert_not_called()


def test_serve_does_not_write_through_a_linked_lock_file(project, tmp_path):
    unrelated = tmp_path / "unrelated.txt"
    unrelated.write_text("original contents", encoding="utf-8")
    (project.data_dir / "server.lock").symlink_to(unrelated)

    with pytest.raises(OSError):
        cli._serve(project, open_browser=False)
    assert unrelated.read_text(encoding="utf-8") == "original contents"


@pytest.mark.parametrize("requested_loopback", [False, True])
def test_init_keeps_running_panels_network_policy(project, monkeypatch, requested_loopback):
    if requested_loopback:
        monkeypatch.setenv("DEEPWIKI_MACOS_LOOPBACK", "1")
    else:
        monkeypatch.delenv("DEEPWIKI_MACOS_LOOPBACK", raising=False)
    health = {
        "project_id": project.project_id, "build_id": "earlier-build",
        "can_shutdown": True, "macos_loopback": not requested_loopback,
    }
    request = Mock(return_value=(200, json.dumps(health).encode()))
    monkeypatch.setattr(cli, "_panel_request", request)
    launch = Mock()
    browser = Mock()
    monkeypatch.setattr(cli.subprocess, "Popen", launch)
    monkeypatch.setattr(cli, "_open_panel", browser)

    with pytest.raises(ValueError, match="offline"):
        cli._start_panel(project, open_browser=True)
    request.assert_called_once_with(project, "GET", "/api/health")
    launch.assert_not_called()
    browser.assert_not_called()
