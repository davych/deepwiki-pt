"""CLI entry points for starting and reusing a project's local panel."""

import argparse
import fcntl
import http.client
import json
import logging
import os
from pathlib import Path
from secrets import token_urlsafe
import socket
import stat
import subprocess
import sys
import time
import webbrowser

from .build import BUILD_ID
from .offline import run_offline
from .project import Project


PANEL_TIMEOUT = 8
MIGRATION_TIMEOUT = 120
POLL_INTERVAL = 0.1


def _panel_request(
    project: Project, method: str, path: str, headers: dict[str, str] | None = None, *, timeout: float = 0.5,
) -> tuple[int, bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", project.port, timeout=timeout)
    try:
        connection.request(method, path, headers=headers or {})
        with connection.getresponse() as response:
            return response.status, response.read(4096)
    finally:
        connection.close()


def _running_panel(project: Project) -> dict | None:
    try:
        status, body = _panel_request(project, "GET", "/api/health")
        state = json.loads(body) if status == 200 else None
    except (http.client.HTTPException, OSError, ValueError, RecursionError):
        return None
    if not isinstance(state, dict) or state.get("project_id") != project.project_id:
        return None
    if os.environ.get("DEEPWIKI_MACOS_LOOPBACK") == "1" and not state.get("macos_loopback"):
        raise ValueError("该项目的面板已在常规模式运行。停止它后再用 offline 启动。")
    return state


def _wait_for_panel(project: Project, child: subprocess.Popen | None = None) -> bool:
    is_migrating = not project.database.exists() and project.legacy_database.is_file()
    until = time.monotonic() + (MIGRATION_TIMEOUT if is_migrating else PANEL_TIMEOUT)
    while time.monotonic() < until:
        child_exited = child is not None and child.poll() is not None
        state = _running_panel(project)
        if state is not None:
            if state.get("build_id") != BUILD_ID:
                raise ValueError("该项目正在运行其他版本的面板。请运行 deepwiki init 检查升级。")
            return True
        if child_exited:
            break
        time.sleep(POLL_INTERVAL)
    return False


def _open_panel(project: Project, open_browser: bool) -> None:
    print(project.url, flush=True)
    if open_browser:
        webbrowser.open(project.url)


def _open_lock_file(path: str, flags: int) -> int:
    fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("面板锁必须是独立的普通文件。")
    except (OSError, ValueError):
        os.close(fd)
        raise
    return fd


def _request_panel_shutdown(project: Project, build_id: str) -> None:
    with open(project.data_dir / "server.lock", encoding="utf-8", opener=_open_lock_file) as lock:
        locked_build = lock.readline(80).strip()
        token = lock.readline(80).strip()
    if locked_build != build_id or not token or not token.isascii():
        raise ValueError("面板进程已变化，请重新运行 deepwiki init。")
    try:
        status, _ = _panel_request(project, "POST", "/api/shutdown", {
            "X-DeepWiki-Request": "panel",
            "Authorization": f"Bearer {token}",
        }, timeout=PANEL_TIMEOUT)
    except (http.client.HTTPException, OSError):
        raise ValueError("无法请求旧版面板退出，请重新运行 deepwiki init。") from None
    if status == 409:
        raise ValueError("面板正在同步或检测模型。请在任务结束后重新运行 deepwiki init。")
    if status != 202:
        raise ValueError("旧版面板未接受退出请求，请重新运行 deepwiki init。")


def _wait_for_shutdown(project: Project) -> None:
    until = time.monotonic() + PANEL_TIMEOUT
    with open(project.data_dir / "server.lock", "a", opener=_open_lock_file) as lock:
        while time.monotonic() < until:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(POLL_INTERVAL)
            else:
                return
    raise ValueError("等待旧版面板退出超时，请重新运行 deepwiki init。")


def _launch_panel(project: Project) -> None:
    log_path = project.data_dir / "server.log"
    with open(log_path, "ab", opener=lambda path, flags: os.open(path, flags, 0o600)) as log:
        child = subprocess.Popen(
            [sys.executable, "-I", "-m", "deepwiki", "serve", "--project", str(project.root), "--no-browser"],
            cwd=project.data_dir,
            env={**os.environ, "DEEPWIKI_DATA_DIR": str(project.data_root)},
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
    if not _wait_for_panel(project, child):
        raise ValueError(f"面板启动失败，请查看 {log_path}")


def _start_panel(project: Project, open_browser: bool) -> int:
    with open(project.data_dir / "launch.lock", "a", opener=_open_lock_file) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = _running_panel(project)
        if state is None:
            _launch_panel(project)
        elif state.get("build_id") != BUILD_ID:
            build_id = state.get("build_id")
            if not isinstance(build_id, str) or state.get("can_shutdown") is not True:
                raise ValueError("旧版面板不支持自动升级。请在同步结束后停止旧进程，再重新运行 deepwiki init。")
            if state.get("macos_loopback") and os.environ.get("DEEPWIKI_MACOS_LOOPBACK") != "1":
                raise ValueError("面板正在仅回环模式运行。请用 deepwiki offline 启动 init 以升级。")
            _request_panel_shutdown(project, build_id)
            _wait_for_shutdown(project)
            _launch_panel(project)
    _open_panel(project, open_browser)
    return 0


def _serve(project: Project, open_browser: bool) -> int:
    import uvicorn

    from .web import create_app

    with open(project.data_dir / "server.lock", "a+", encoding="utf-8", opener=_open_lock_file) as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if not _wait_for_panel(project):
                raise ValueError("已有面板进程占用项目锁，但面板没有响应。") from None
            _open_panel(project, open_browser)
            return 0

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                listener.bind(("127.0.0.1", project.port))
            except OSError:
                raise ValueError(f"项目端口 {project.port} 无法绑定。") from None
            listener.listen()
            shutdown_token = token_urlsafe(32)
            os.fchmod(lock.fileno(), 0o600)
            lock.seek(0)
            lock.truncate()
            lock.write(f"{BUILD_ID}\n{shutdown_token}\n")
            lock.flush()

            async def stop_server() -> None:
                server.should_exit = True

            app = create_app(project, shutdown_token=shutdown_token, on_shutdown=stop_server)
            if open_browser:
                import threading

                def open_when_ready() -> None:
                    if _wait_for_panel(project):
                        webbrowser.open(project.url)

                threading.Thread(target=open_when_ready, daemon=True).start()
            print(project.url, flush=True)
            provider_logger = logging.getLogger("deepwiki.provider")
            provider_logger.addHandler(logging.StreamHandler())
            provider_logger.setLevel(logging.INFO)
            provider_logger.propagate = False
            config = uvicorn.Config(app, access_log=False, proxy_headers=False, server_header=False, ws="none")
            server = uvicorn.Server(config)
            server.run(sockets=[listener])
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="deepwiki")
    parser.add_argument("--project", type=Path, help="项目目录，默认为当前目录")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (("init", "初始化项目并打开面板"), ("serve", "启动已有项目的面板")):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--project", type=Path, default=argparse.SUPPRESS, help="项目目录")
        command.add_argument("--no-browser", action="store_true", help="跳过自动打开浏览器")
    offline = commands.add_parser("offline", help="在 macOS 上以仅回环网络运行命令")
    offline.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    try:
        if args.command == "offline":
            arguments = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
            run_offline(arguments)
            return 0
        project = Project.open(args.project or Path.cwd(), initialize=args.command == "init")
        if args.command == "init":
            return _start_panel(project, not args.no_browser)
        return _serve(project, not args.no_browser)
    except (OSError, ValueError) as error:
        print(f"deepwiki: {error}", file=sys.stderr)
        return 1
