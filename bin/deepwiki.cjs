#!/usr/bin/env node

const { spawnSync } = require("node:child_process");
const path = require("node:path");

const packageRoot = path.resolve(__dirname, "..");
const configuredPython = process.env.DEEPWIKI_PYTHON;
const candidates = configuredPython
  ? [configuredPython]
  : ["python3", "python3.11", "python3.12", "python3.13", "python3.14", "python"];

function findPython() {
  for (const candidate of candidates) {
    const result = spawnSync(candidate, ["-I", "-c", "import sys; sys.exit(sys.version_info < (3, 11))"], {
      cwd: packageRoot,
      stdio: "ignore",
    });
    if (result.status === 0) return candidate;
  }
  return null;
}

const python = findPython();
if (!python) {
  console.error("DeepWiki 需要 Python 3.11 以上。可用 DEEPWIKI_PYTHON 指定 Python 的绝对路径。");
  process.exit(1);
}

const bootstrap = path.join(packageRoot, "npm", "bootstrap.py");
const result = spawnSync(python, ["-I", bootstrap, ...process.argv.slice(2)], { stdio: "inherit" });
if (result.error) console.error(`DeepWiki 启动失败：${result.error.message}`);
if (result.signal) process.kill(process.pid, result.signal);
process.exit(result.status ?? 1);
