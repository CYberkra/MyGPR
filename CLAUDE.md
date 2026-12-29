# MyGPR v0.15.1 — UAV-GPR 基覆界面勘探工作台

## 项目概述

MyGPR 是面向 GPR / UAV-GPR 野外勘探项目的桌面软件，PyQt6 + qfluentwidgets。
在 [CDUT-UavGPR 总平台](https://github.com/MuseLinn/CDUT-UavGPR-Controller) 中承担处理、成像解释与成果交付；主仓库负责硬件采集、传感器与机载/地面通信。接口或统一发行变更先查 [平台对接说明](docs/developer/CDUT_PLATFORM_INTEGRATION.md)。
流程：项目建档 → 测线导入与预检 → 雷达/RTK/IMU 同步 → 测线处理 → 界面标注 → 空间成果 → 成果报告。

主界面五个顶层页签（顶部横排 SlimSegment 分段）：`项目 / 处理 / 解释 / 空间信息 / 设置`。Agent 位于全局右侧副驾驶抽屉，显示 Kimi Code 连接和处理方案；供应商登录在设置页的 Agent 分类中，任务记录仍在底部输出面板的“任务”页签中。首页启动内容并入项目工作区；旧 `homeInterface` 路由兼容。

页面骨架统一约定（布局统一轮）：页内不再放大标题（页签条已标明当前页）；侧栏一律
`CollapsiblePanel + make_scroll_column`，宽度两档 `SIDE_TOOL_WIDTH=320` / `SIDE_FORM_WIDTH=360`；
设置/交付等单列表单页经 `wrap_centered` 限宽 760 居中；底部 OutputPanel 高度由主窗口
竖向 QSplitter 拖拽分配（收展瞬时）。

## 运行与测试

自动化测试与冒烟默认由 GitHub Actions 执行；未经用户在当前任务中明确要求，
不在本机运行 pytest 或会间接启动测试的质量门禁。具体入口与证据要求见
[测试策略](docs/developer/TESTING_STRATEGY.md)。本机可阅读代码、审查差异及做静态检查。

```bash
# 支持 Python 3.12–3.13；依赖版本和 Windows 安装命令见 README.md / AGENTS.md
source .venv/Scripts/activate          # Git Bash
python app_qt.py                       # 启动 GUI
python cli_batch.py --help             # 无头批处理入口
```

## 架构分层

```text
app_qt.py                      # GUI 入口（DPI PassThrough、主题、--smoke、CDUT --live-session）
ui/                            # PyQt6 前端
  main_window.py               # FluentWindow 纯组装器（六页/顶部 SlimSegment 页签/主题/竖向 QSplitter 面板/快捷键/后端门控）
  page_coordinator.py          # 跨页信号链薄门面（窗口服务接口 + 三段委派）
  coordinator_project.py       #   └ ProjectChain：项目/测线/成果/导入/删除链
  coordinator_processing.py    #   └ ProcessingChain：处理/AutoTune/速度/C 扫切片/解释
  coordinator_jobs.py          #   └ JobHub：任务事件三视图同构扇出、取消/清理
  dialogs.py                   # 接线器/controllers 许可的唯一对话框模块（函数式 API）
  geo_utils.py                 # 覆盖统计纯函数（haversine，无 Qt 依赖）
  desktop_backend_facade.py    # ui→core/domain/application 统一导入通道（架构门禁例外）
  pages/                       # 六个顶层导航页；任务页由底部输出面板承载；含首页兼容组件
  widgets/                     # BScanView / CollapsiblePanel / OutputPanel 等
  controllers/                 # Qt 控制器：run_command + 命令对象；存量 run_worker；信号回主线程
mygpr/                         # 后端分层（新代码走这里）
  interfaces/backend.py        # MyGPRBackend.create_default()
  application/                 # acquisition / processing / project / ... 服务
  domain/                      # 领域模型
  infrastructure/              # 适配器，调用 core/ 遗留内核
core/                          # 遗留内核（仍活跃）：gpr_data_model、field_*、
                               # sensor_sync、chunked_gpr_io、storage_primitives
PythonModule/                  # 算法包装器，经 method registry + cli_batch 动态加载
cli_batch.py                   # 无头批处理入口（pyproject: mygpr-batch）
tests/                         # pytest；sample_data/ 是测试夹具，勿删
```

## 工程约束

- 新长任务走 controller `run_command` + 命令对象和 JobBridge；存量 `run_worker` 仍存在。协作式取消、阶段进度、信号回主线程；工作线程不得直接碰 Qt 控件。
- 大文件用 mmap/分块 I/O（`core/chunked_gpr_io.py`），不得为预检/显示整体读入 RAM。
- GPR 存储 float32；文件先写隐藏临时文件再原子替换（`core/storage_primitives.py`）。
- Windows 注意：只读句柄 `os.fsync` 会抛 Errno 9，统一用 `fsync_file()`（已容忍不支持的平台）。
- `PythonModule/` 方法靠注册表动态 import，静态 grep 不到引用≠死代码；删除前对照 `core/method_registry_metadata.py`。
- `scripts/run_mutation_contract.py`、`generate_schema_catalog.py`、`audit_test_redundancy.py` 被 `config/schema_catalog.json` 治理注册，不可移动。

## 测试与质量

```bash
python scripts/check_python_compile.py
python scripts/check_architecture.py
```

GUI/DPI、多 GB 真实数据和传感器文件必须在 Windows 目标机验收。

## 文档与规格

- 现行规格入口：[docs/superpowers/specs/README.md](docs/superpowers/specs/README.md)。三页 UI 方案和旧打包说明属于历史记录；当前工作台合同见 2026-10-16 规格。
- 安装依赖以 `requirements.txt` / `requirements-gui.txt` 和 `pyproject.toml` 为准；开发与构建工具分别见对应 requirements 文件。
- 项目导入范围、CDUT 采集 HDF5 语义见 [数据格式参考](docs/user/reference/数据格式参考.md)。格式注册表里的读取能力与项目向导接入状态分别核验。

## Agent skills

### Issue tracker

Issues 与 PRD 追踪在 GitHub Issues（CYberkra/MyGPR），操作用 `gh` CLI。详见 `docs/agents/issue-tracker.md`。

### Triage labels

使用 mattpocock/skills 默认五角色标签：`needs-triage` / `needs-info` / `ready-for-agent` / `ready-for-human` / `wontfix`。详见 `docs/agents/triage-labels.md`。

### Domain docs

单上下文布局：仓库根部 `CONTEXT.md` + `docs/adr/`（由 domain-modeling 类技能按需懒创建）。详见 `docs/agents/domain.md`。
