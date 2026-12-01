"""CLI entry points for starting and reusing a project's local panel."""

import argparse
import fcntl
import http.client
import json
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import webbrowser

from .offline import run_offline
from .project import Project


def _is_project_running(project: Project) -> bool:
    connection = http.client.HTTPConnection("127.0.0.1", project.port, timeout=0.5)
    try:
        connection.request("GET", "/api/health")
        with connection.getresponse() as response:
            state = json.loads(response.read(4096)) if response.status == 200 else {}
    except (http.client.HTTPException, OSError, ValueError, AttributeError):
        return False
    finally:
        connection.close()
    if not isinstance(state, dict) or state.get("project_id") != project.project_id:
        return False
    if os.environ.get("DEEPWIKI_MACOS_LOOPBACK") == "1" and not state.get("macos_loopback"):
        raise ValueError("该项目的面板已在常规模式运行。停止它后再用 offline 启动。")
    return True


def _wait_for_panel(project: Project, child: subprocess.Popen | None = None) -> bool:
    until = time.monotonic() + 8
    while time.monotonic() < until:
        if _is_project_running(project):
            return True
        if child is not None and child.poll() is not None:
            return _is_project_running(project)
        time.sleep(0.1)
    return False


def _open_panel(project: Project, open_browser: bool) -> None:
    print(project.url, flush=True)
    if open_browser:
        webbrowser.open(project.url)


def _start_panel(project: Project, open_browser: bool) -> int:
    if not _is_project_running(project):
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
    _open_panel(project, open_browser)
    return 0


def _serve(project: Project, open_browser: bool) -> int:
    import uvicorn

    from .web import create_app

    with (project.data_dir / "server.lock").open("a") as lock:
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
            app = create_app(project)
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
            uvicorn.Server(config).run(sockets=[listener])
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
