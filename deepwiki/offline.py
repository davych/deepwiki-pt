"""Apply a loopback-only network policy to a process and its descendants."""

import os
import sys


MACOS_PROFILE = """(version 1)
(allow default)
(deny network*)
(allow network-bind (local ip "localhost:*"))
(allow network-inbound (local ip "localhost:*"))
(allow network-outbound (remote ip "localhost:*"))
"""


def run_offline(command: list[str]) -> None:
    if sys.platform != "darwin":
        raise ValueError("offline 启动器仅支持 macOS。Linux 请在启用 lo 的独立网络命名空间内运行。")
    if not command:
        raise ValueError("请指定要在回环网络内运行的命令。")
    environment = {
        key: value for key, value in os.environ.items()
        if key.lower() not in {"http_proxy", "https_proxy", "all_proxy", "no_proxy", "ollama_host"}
    }
    environment.update(OLLAMA_NO_CLOUD="1", OLLAMA_HOST="127.0.0.1:11434", DEEPWIKI_MACOS_LOOPBACK="1")
    executable = "/usr/bin/sandbox-exec"
    os.execve(executable, [executable, "-p", MACOS_PROFILE, *command], environment)
