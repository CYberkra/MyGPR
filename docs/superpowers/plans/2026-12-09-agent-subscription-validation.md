# MyGPR Agent 订阅连接预验证

日期：2026-12-09。范围：Kimi Code 与 ChatGPT 订阅接入的低成本验证。未修改产品代码、未读取或导出凭据、未人工输入 API Key；用户确认本机 Kimi CLI 当前账号为 Kimi Code 订阅。

## 结论

- GPT：本机 Codex CLI 的 ChatGPT 登录可完成一次最小模型调用。此结果只证明 Codex CLI 自身能使用当前 ChatGPT 登录，不证明 MyGPR 已获 Sign in with ChatGPT 资格或已完成自己的 OAuth 接入。
- Kimi Code：用户确认本机 CLI 登录的是 Kimi Code 订阅账号。随后在空临时目录用 `tools: []` Agent profile 做了固定文本调用，CLI 2.9.1 返回预期文本，流式事件没有工具调用。此处验证的是 CLI 运行路径，不是 MyGPR 连接器。
- Kimi CLI 会把 `-p` 调用保存为本地 session。本次安全验证的 session 已通过官方 ACP `session/delete` 成功删除；临时 Agent 文件和目录也已清理。
- 后续重点是评估 MyGPR 如何调用 CLI、稳定读取回复并删除每次 session；若清理失败，应告知用户该请求会留在 Kimi 本地会话记录。ChatGPT 仍需确认 MyGPR 私有客户端资格，再做 MyGPR 自有 OAuth 流程验证。

## 2026-12-10 桥接原型结果

- 新增 `mygpr/infrastructure/agents/kimi_code_cli.py`，使用 Kimi Code 官方 CLI 的 `-p` + `stream-json` 路径，固定模型 `kimi-code/kimi-for-coding`，Agent profile 为 `tools: []` / `subagents: []`，并用空临时工作目录和空 Skills 目录启动。
- 对提示词、工具事件、取消、超时、流错误和进程退出做了处理；对每次运行按唯一临时 `cwd` 调 ACP `session/list`，删除匹配会话并再次查询，只有确认列表为空才返回成功。
- `.venv` 下定向 pytest：`tests/test_kimi_code_cli_bridge.py`，5 项通过，覆盖订阅路由参数、环境变量过滤、文本流、预取消、运行中取消、工具调用拦截、session 删除和清理失败告警。测试使用模拟 CLI，不证明 Kimi 服务端行为。
- 使用本机 Kimi Code 订阅账号发出一条固定提示 `Reply exactly: MYGPR_KIMI_BRIDGE_OK`，收到同样文本，模型别名为 `kimi-code/kimi-for-coding`；桥接器在返回前通过 ACP 删除并核实本次会话已从按 `cwd` 过滤的列表中消失。未发送项目名、测线、波形、文件路径或坐标。
- 首次原型调用使用了本机 2.9.1 不支持的 `--print` / `--input-format`，返回码为 1。复核本机 `kimi --help` 后改为其支持的 `-p` 路径；失败运行也经过同一目录级 ACP 清理流程。
- 2.9.1 必须通过 `-p` 命令行参数传提示词，无法像这版 CLI 一样从 stdin 输入。因此提示文字可能被同一 Windows 用户下的本机进程检查工具看到；本次仅传固定无敏感文本。正式接入前需将此限制加入授权说明，并限制发送字段与长度。
- `tools: []` 限制模型工具，但 Kimi 用户级 hooks/plugins 由官方 CLI 自己加载和执行。本次没有读取 CLI 配置，也没有核实或屏蔽用户 hooks；不能据此保证本机没有用户级脚本运行。正式接入前要使用 MyGPR 管理的独立 `KIMI_CODE_HOME` 并让用户在该环境通过官方流程登录，或明确授权复用现有 CLI 配置后再评估其 hooks/plugins。
- 原型没有接入设置页、Agent 页、项目上下文、MyGPR 作业或打包；不代表产品功能已开放。先前仓库目录误触发且 session ID 未记录的 `--help` 调用仍不能确认已删除。

## Kimi Code

### 环境观察

- 命令：`kimi --version`，输出 `2.9.1`。
- `kimi --help` 显示支持设备码登录命令 `kimi login`、非交互模式 `-p` 和独立 `--agent-file`。
- 官方文档说明 Kimi Code CLI 可用设备码 OAuth 登录；自定义 Agent 的 `tools: []` 可禁用全部工具。`kimi web` 的本地 Server API 当前为 Beta。

### 意外调用与边界

- 本轮误将 `kimi -p --help` 当作帮助查询。CLI 将 `--help` 作为提示词，实际在仓库目录启动了一次推理。收到回复内容后已中断。
- 提示词只有字面字符串 `--help`，没有附加雷达矩阵或用户任务。由于 CLI 在仓库目录运行且默认 Agent 可使用文件工具，不能排除它读取了仓库说明或其他文件；实际读取范围未核实。该意外 session 的 ID 没有捕获，未尝试手工修改 Kimi session 数据目录。
- 这次调用没有证明登录来源是 Kimi Code 订阅，也没有验证无 API Key、无工具或隔离运行；不可作为验收通过证据。

### 尚需验证

1. 验证 MyGPR 能通过固定 CLI 入口传入 `--agent-file` / `tools: []`，并稳定读取、取消及处理错误；本次只验证了人工启动的 CLI 调用。
2. 每次调用拿到 session ID 后，通过官方 ACP `session/delete` 删除；覆盖取消、崩溃和删除失败路径，并验证已删除的 session 不再出现在列表中。
3. 验证运行时不会通过环境变量或普通配置切换到 API Key；不读取或记录密钥值。
4. 确认 Kimi Code 订阅允许 MyGPR 这类 GPR 工作流使用，并核对套餐用量、模型路由和数据政策。
5. 若改用 Kimi 本地 Server API，它仍为 Beta，需单独评估版本稳定性；本次 CLI 验证不覆盖此路径。

## ChatGPT / GPT

### 环境观察

- `codex --version` 输出 `codex-cli 0.174.0-alpha.17`；`codex login status` 输出 `Logged in using ChatGPT`。
- 使用 `codex exec --skip-git-repo-check --ephemeral --sandbox read-only --cd <空临时目录>` 发送单条提示词 `Reply with exactly: GPT_SUBSCRIPTION_OK`，返回 `GPT_SUBSCRIPTION_OK`，模型为 `gpt-6-luna`。本次调用没有提供项目文件、波形或其他 GPR 数据。
- 这只证明本机 Codex CLI 当前可用 ChatGPT 登录完成推理。Codex 启动期间有全局 GitHub MCP 认证失败和忽略未知配置项的警告；模型回复仍成功，这些警告不证明 MyGPR 接入有效。
- `codex app-server --help` 将 app-server 标记为 experimental。本机版本不适合作为已验证的稳定产品依赖。

### 产品资格与集成边界

- OpenAI 官方 SIWC 文档说明 ChatGPT 计划额度可通过 OAuth 授权给合格应用；开放范围为开源合作方和获选私有客户端。MyGPR 的许可证是专有许可，不能默认套用开源客户端流程，需先确认私有应用资格。
- 官方 Codex app-server 路径要求应用通过 SIWC 获得自己的 OAuth access token，并负责刷新，再传给子进程。不能从本机 Codex CLI 账户缓存提取 token 来代替 MyGPR 的授权。
- 因此，当前 GPT 结果是“本机订阅调用通过；MyGPR 连接仍未验证”。

## 验收状态

| 项目 | 当前状态 | 通过条件 |
| --- | --- | --- |
| Kimi Code 订阅认证 | 用户已确认；CLI 固定提示有回复 | MyGPR 适配器在用户选定的 Kimi Code 账号下运行，不注入 API Key |
| Kimi 工具隔离 | CLI 2.9.1 验证通过 | 空目录、`tools: []`、stream-json 输出无工具事件；尚需覆盖取消/异常路径 |
| Kimi session 清理 | 本次 session 已通过 ACP 删除 | 产品每次调用后删除并核实；删除失败时明确提示本地留存 |
| ChatGPT 本机订阅 | Codex CLI 路径通过 | 最小调用已由 ChatGPT 登录返回文本 |
| MyGPR ChatGPT OAuth | 未验证，资格门槛待确认 | OpenAI 确认 MyGPR 私有客户端资格；MyGPR 自有 SIWC 授权、token 更新、请求限制和撤销流程通过 |
| Codex app-server 依赖 | 未通过产品稳定性审查 | 不再是 experimental，或改为直接 SIWC Responses 调用并独立验证 |

## 官方依据

- [Kimi Code CLI 登录](https://moonshotai.github.io/kimi-code/en/guides/getting-started.html)、[自定义 Agent 工具权限](https://moonshotai.github.io/kimi-code/en/customization/agents)、[ACP session 删除](https://moonshotai.github.io/kimi-code/en/reference/kimi-acp.html)、[本地 Server API（Beta）](https://moonshotai.github.io/kimi-code/en/reference/server-api.html)。
- [Sign in with ChatGPT 范围](https://developers.openai.com/siwc/quickstart)、[Codex app-server OAuth 路径](https://developers.openai.com/siwc/token-sharing-open-source/codex-app-server)、[SIWC 预览限制](https://developers.openai.com/siwc/token-sharing-open-source/preview-limitations)。
- MyGPR 许可：[LICENSE](../../../LICENSE)。

## 2026-12-10 MyGPR Kimi 订阅连接界面

- 新增 `mygpr/infrastructure/agents/kimi_code_subscription.py`：把官方 CLI 的 `KIMI_CODE_HOME` 固定到 `%LOCALAPPDATA%/MyGPR/agents/kimi-code`，按官方 `config.toml` 的 OAuth provider 配置及本地凭据文件是否存在展示登录状态；不读取 token 文件内容，不读取或复制全局 Kimi 登录资料。状态表示本地 OAuth 配置和凭据存在，不代表 token 当前有效或服务可达。
- 设置页新增 Agent 分类，使用 `kimi login` 启动官方设备码登录，临时显示授权链接和设备码；退出按官方 `/logout` 的本地语义删除 MyGPR 独立目录中的 `credentials/kimi-code.json`，保留 provider 和模型配置。CLI 不存在时提供安装指南。登录使用受限环境变量集合，并强制指定 MyGPR 独立数据目录；API Key 路径不开放。
- 顶部导航新增 Agent 页签，位于项目之后；此页显示 Kimi Code 连接状态并跳转到“设置 → Agent”。Agent 对话、项目上下文和任务执行仍未开放。
- 依据：[Kimi CLI 命令](https://moonshotai.github.io/kimi-code/en/reference/kimi-command.html)、[KIMI_CODE_HOME 环境变量](https://moonshotai.github.io/kimi-code/en/configuration/env-vars.html)、[Kimi 数据位置](https://moonshotai.github.io/kimi-code/en/configuration/data-locations.html)。官方文档说明 `kimi login` 使用 OAuth 设备码流程，`KIMI_CODE_HOME` 控制配置、session 和 OAuth 凭据的存储根目录。
- 当日随后完成 Windows 真实桌面 OAuth 验收，结果见本节末尾；不再把真实登录、重启、退出和重连列为未执行项。

### 2026-12-10 订阅连接层收敛

- 继续复用官方开源 [MoonshotAI/kimi-code](https://github.com/MoonshotAI/kimi-code) 的 `login`、凭据管理和 ACP 能力；退出遵循官方 `OAuthManager.logout()` 的本地凭据删除语义，不引入第三方 OAuth/token 转发器，也不自行实现 OAuth 设备授权或刷新协议。
- `kimi_code_subscription.py` 现在是登录与请求共用的配置边界：二者都强制使用 `%LOCALAPPDATA%/MyGPR/agents/kimi-code`，忽略父进程传入的其他 `KIMI_CODE_HOME`，过滤密钥和路由覆盖，关闭遥测与 CLI 自动更新。
- 本地状态只识别官方 `managed:kimi-code` OAuth provider，并接受官方 `.com` / `.ai` 订阅路由；读取范围限 MyGPR 独立 `config.toml`，凭据仅检查 `credentials/kimi-code.json` 是否存在而不打开。请求前还会检查固定模型 `kimi-code/kimi-for-coding` 是否已由登录流程配置。
- 设置页区分运行时缺失、未连接、本地已登录和配置异常；本地已登录不再暗示 token 或服务已经在线验证。登录输出支持截断设备码行、取消、超时、网络/拒绝等可操作错误；主窗口关闭时会终止仍在运行的登录进程。
- UI 通过 `desktop_backend_facade.py` 获取非敏感连接状态和受限进程环境，不直接依赖 Agent 基础设施。
- 新增 `tests/test_kimi_code_subscription.py` 与 `tests/test_kimi_code_provider_settings.py`，并扩展 `tests/test_kimi_code_cli_bridge.py`：覆盖官方 provider/路由、环境隔离、未登录拒绝启动、设备码展示、登录/退出最终状态和错误脱敏。按仓库约定，本机未运行 pytest，新增用例待 GitHub CI；本机仅执行 `py_compile` 与定向 Ruff 检查。
- Windows 真实桌面验收已完成；尚未用该独立 profile 再发一次产品桥接请求。Agent 项目上下文、处理计划和作业提交仍未开放。

### 2026-12-10 Windows 真实桌面验收

- 从 MyGPR 的“Agent → 管理连接 → 设置 → Agent”发起真实 `kimi login`，官方设备授权完成后，设置页与 Agent 页均显示“本地已登录”。使用独立 `MYGPR_SETTINGS_FILE` 和日志目录，登录资料仍由官方 CLI 写入固定的 MyGPR `KIMI_CODE_HOME`。
- 首轮发现设备码被后续的 `Code expires in …` 行覆盖为 `expires`。依据官方 `apps/kimi-code/src/cli/sub/login-flow.ts` 的实际输出，要求设备码前必须出现 `:`、`=` 或 `is`，并新增官方完整输出顺序的回归用例；重连时已显示正常设备码。
- 正常关闭并重启后，Agent 页仍显示“本地已登录”，确认独立 profile 的登录识别可跨进程保留。
- 首轮退出失败，实际错误为 `unknown command 'logout'`；当前官方 CLI 只提供非交互 `login`，没有非交互 `logout` 子命令。按官方 `OAuthManager.logout()` 与 `FileTokenStorage.remove()` 改为仅删除 MyGPR 独立 `credentials/kimi-code.json`，并让状态检测同时要求配置有效和该凭据存在。再次点击退出后，界面显示“未连接”和“已退出 Kimi Code 登录”。
- 退出后再次完成真实设备授权，设置页和 Agent 页均恢复“本地已登录”；最终保留登录状态。验收产生的旧实例已正常关闭，仅保留最新实例。
- 未读取、复制或记录真实 token，未改动全局 Kimi 配置。修复后相关 Python 文件的 `py_compile`、模块导入、定向 Ruff（`All checks passed!`）与 `git diff --check` 均通过。按仓库约定未在本机运行 pytest；新增及更新用例仍待 GitHub CI 验证。
