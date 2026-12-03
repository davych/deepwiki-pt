# DeepWiki

给现有项目启动一个只绑定到 `127.0.0.1` 的 Wiki 面板。每次点击 **Sync**，DeepWiki 都从项目当前文件重新捕获快照、生成 Wiki 并建立全文索引。页面、行号引用和 MCP 使用同一份已发布快照。

## 安装和使用

需要 macOS 或 Linux、Python 3.11 以上。选择 **Codex** 时需要安装 Codex CLI 并完成登录，生成任务中的源码片段会随请求发往云端。选择 **Ollama** 时直接调用本机 Ollama API，需要启动 Ollama 服务并安装支持结构化输出的模型，无需安装或配置 Codex CLI。

### 通过 npx 从 GitHub 启动

```sh
npx --yes 'github:davych/deepwiki-pt#main' init --project /path/to/project
```

首次运行会安装并缓存 Python 依赖。已缓存的运行环境会在后续调用中复用。需要指定解释器时，可设置 `DEEPWIKI_PYTHON` 为 Python 的绝对路径。

若仓库通过 GitHub SSH 密钥访问，可以把命令中的包地址替换为 `'git+ssh://git@github.com/davych/deepwiki-pt.git#main'`。如果 npm 的 Git 安装策略报错，可在包地址前加 `--allow-git=all`。严格离线时，可提前按下方的 Python 方式安装，再直接运行 CLI。

### 通过 Python 安装

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/deepwiki init --project /path/to/project
```

在项目目录运行 `deepwiki init` 可以省略 `--project`。首次运行会写入 `.deepwiki.toml` 并打开面板。再次运行会核对后台面板的构建标识。如果已安装不同版本，`init` 会将空闲的面板重启到已安装版本，继续使用同一端口和数据目录。正在同步或检测模型时，请等任务结束后重试。首次从不支持自动升级的版本迁移时，请先停止旧进程，再运行 `init`。可用 `deepwiki serve --project /path/to/project` 在前台启动，使用 `--no-browser` 跳过打开浏览器。

在 **本机设置** 中为 **规划 Wiki** 和 **撰写 Wiki 页面** 分别选择 Provider、模型及该模型支持的推理强度，再点 **保存并检测**。规划阶段决定页面主题、问题和参考文件。撰写阶段根据规划及源码证据生成正文和引用。选择 Codex 的阶段需要检查 CLI，面板会展示找到的路径和版本；若通过 PATH 找不到 Codex，可填入绝对路径。两个阶段都选择 Ollama 时不会检查 Codex CLI。检测成功后点击 **Sync**，在 **同步记录** 查看发布结果和跳过原因。同步失败时仍可打开旧 Wiki 和快照里的源码。

需要分段执行时，先点 **仅构建索引**。完成后任务会暂停，保留冻结源码和已构建的语义索引；准备好模型设置后，点 **继续生成 Wiki** 进入规划和逐篇撰写。模型上下文不足时任务也会暂停，已经完成的规划和页面会保存。调高本机 Ollama 的 context length 后，再点 **继续生成 Wiki**，会读取最新的模型设置并从未完成处继续，无需重新冻结源码或重建已完成的索引。手动 **暂停同步** 或重启面板后，也可以继续保存的进度。

续跑使用原来冻结的源码。若要收录项目的新改动，点 **重新构建**，从当前文件创建新任务。只有全部页面完成后才发布新快照。

大型项目的目录按项目概览、应用与共享包、开发交付分组。DeepWiki 先从冻结的源码发现实际模块和流程，再按组规划和逐篇撰写。文章可以包含有源码行号支持的执行步骤、比较表、参考文件和关联页面。分组生成完成后统一发布。

`.deepwiki.toml` 可随项目分发。维护者可填写主要入口、模块与需要讲清楚的跨模块流程。

```toml
[wiki]
entry_files = ["src/main.ts"]

[wiki.modules]
"订单" = ["src/orders"]
"库存" = ["src/inventory"]

[wiki.flows]
"取消订单后什么时候释放库存" = ["src/orders", "src/inventory", "tests/cancel.test.ts"]
```

默认排除依赖、构建目录、缓存和常见敏感文件，跳过符号链接。在有 Git 的工作区中，默认遵循 Git 忽略规则并收录尚未提交的正常源码。如需索引 Git 忽略的文件，可在 `.deepwiki.toml` 的 `[scan]` 中设置 `respect_gitignore = false`。规划识别 `package.json` 声明的 npm 工作区，使用路由、业务实现和跨包导入组织目录与正文证据。

项目根目录下的 `deepwiki.sqlite3` 保存已发布 Wiki 和源码快照。相同内容的源码只压缩存储一份，搜索支持文件名、符号和快照全文。首次启动新版时，DeepWiki 会将旧目录中的已发布快照迁移到根目录，并保留原数据库作备份。**同步记录**会显示项目配置和数据库的完整路径。

本机 Ollama 装有 embedding 模型时，**Sync** 会为冻结的源码建立语义索引，同一模型和未变文件的向量可直接复用。可用 `DEEPWIKI_EMBEDDING_MODEL` 选择已安装的模型。搜索优先返回精确匹配，并结合代码片段和已发布 Wiki 的流程引用理解自然语言查询，最终返回对应快照的源码和行号。写 Wiki 时，也可以在主题范围内从源码索引找到少量补充证据。向量生成只请求本机 Ollama，模型或索引不可用时仍可按路径、符号和文本搜索，同步也继续使用已有的源码取证逻辑。

面板端口、日志和本机模型设置默认位于 macOS 的 `~/Library/Application Support/DeepWiki` 或 Linux 的 `$XDG_DATA_HOME/deepwiki`，Linux 无 XDG 配置时用 `~/.local/share/deepwiki`。可用 `DEEPWIKI_DATA_DIR` 指定这些本机数据的位置。

## MCP

在面板开启 MCP 后，复制显示的回环 URL 到支持 Streamable HTTP 的客户端。工具依次支持以下操作。

| 工具 | 返回内容 |
| --- | --- |
| `list_wiki_pages()` | 当前快照 ID、页面标题和摘要 |
| `read_wiki_page(snapshot_id, page_id)` | 内容、关联页面及可打开的快照源码引用 |
| `search_code(snapshot_id, query)` | 与路径、符号或文本匹配的片段，以及语义索引可用时相关的原文和行号 |

使用同一个 `snapshot_id` 查页面和源码，能在下一次发布期间继续读取原来的证据。关闭 MCP 后，该项目的端点返回 404。

## 仅回环网络运行

先安装应用依赖和模型权重，在 **本机设置** 中将两个阶段的 Provider 都设为 **Ollama**。macOS 可用 DeepWiki 的 `offline` 启动器给命令及其子进程施加仅回环的出网策略。用不同终端启动 Ollama 和项目面板。启动前，确保 `127.0.0.1:11434` 未被另一个 Ollama 进程占用。

```sh
deepwiki offline -- env OLLAMA_CONTEXT_LENGTH=16384 ollama serve
deepwiki offline -- deepwiki init --project /path/to/project
```

启动器会设置 `OLLAMA_NO_CLOUD=1`。需要 MCP 问答时，用相同的 `deepwiki offline -- <本地 Agent 命令及参数>` 启动读取端，模型也指向本机。若已有常规模式面板，先停止它再离线启动。浏览器也需要纳入出网边界时，为 `init` 加 `--no-browser`，随后在同一策略下用独立的 Chromium Headless Shell 打开输出的地址。后台面板的日志位于对应项目数据目录的 `server.log`。

Linux 可将 Ollama、DeepWiki 和 MCP 客户端一起放入仅启用 `lo` 的独立网络命名空间。例如在允许用户命名空间的系统上，启动 `unshare --user --map-root-user --net bash`，随后执行 `ip link set lo up`，并在该环境内运行相关进程。Ollama 启动时设置 `OLLAMA_NO_CLOUD=1`、`OLLAMA_HOST=127.0.0.1:11434`。使用 `init --no-browser` 并在同一命名空间内访问面板。

## 测试

```sh
python -m pip install '.[test]'
python -m pytest -q
```

测试使用临时项目，覆盖增删改、快照冻结、跨模块证据、无效结果回滚、全量搜索、三个 MCP 工具和项目隔离。测试的 Codex 替身覆盖超时、取消和结果校验。
