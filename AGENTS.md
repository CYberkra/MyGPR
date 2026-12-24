# AGENTS.md — MyGPR

Guidance for agentic coding tools working in this repository.
All commands below assume this directory is the working directory.

## Scope

- PyQt6 + qfluentwidgets desktop app for (UAV-)GPR data processing, v0.14.1.
- 平台定位：CDUT-UavGPR 的处理、成像软件。
- Main entry points: `app_qt.py` (GUI) and `cli_batch.py` (headless batch).
- 架构与工程约束见 [CLAUDE.md](CLAUDE.md)；设计或验收任务先查 [规格索引](docs/superpowers/specs/README.md)，区分现行合同与历史方案。
- 涉及采集数据对接、远程传输或总平台发布时，先查 [平台对接说明](docs/developer/CDUT_PLATFORM_INTEGRATION.md)，区分主仓库能力、本仓库已支持范围及待对齐项。

## Repo Map

- `app_qt.py` — GUI 入口（DPI PassThrough、`--smoke` 离屏截图、`--live-session` CDUT 采集中实时窗口）。
- `ui/` — Qt 前端：`main_window.py` 组装器 + `page_coordinator.py` 跨页信号链薄门面（委派 `coordinator_project.py` / `coordinator_processing.py` / `coordinator_jobs.py`）+ `dialogs.py` + `geo_utils.py` + `pages/`（五个顶层导航页；Agent 为全局右侧副驾驶抽屉；任务页由底部输出面板承载；首页内容并入项目页）+ `widgets/` + `controllers/` + `desktop_backend_facade.py`（ui→core 统一通道）。
- `mygpr/` — 后端分层：interfaces / application / domain / infrastructure。
- `core/` — 遗留内核（仍活跃），由 mygpr infrastructure 适配器调用。
- `PythonModule/` — 算法包装器；经方法注册表动态加载，静态 grep 不到引用≠死代码。
- `tests/` + `sample_data/` — pytest 与测试夹具。
- `scripts/` — 质量检查/治理脚本；其中被 `config/schema_catalog.json` 注册的不可移动。
- 历史轮次文档与一次性脚本已于 2026-07-30 清理，可从 git 历史（a9fb92e）取回。

## Run / Test

自动化测试、冒烟和质量门禁默认在 **GitHub Actions** 执行。除非用户在当前任务中明确要求，
不在本机运行 pytest、`make gate` 或会启动测试的包装脚本；此约定也适用于子代理。
本机默认只做代码阅读、差异审查、语法与静态检查。增加回归用例后通过 PR CI 或
定向回归工作流验证，记录提交 SHA、run URL 与结果；未推送的修改不能称为已通过 CI。
入口与验收边界见 [测试策略](docs/developer/TESTING_STRATEGY.md)。

Python 支持 **3.12–3.13**（`pyproject.toml`: `>=3.12,<3.14`）；本机 2026-10-14 核验为 3.12.0。依赖基线：

- 核心：numpy 2.5.1、pandas 2.3.3、scipy 1.18.0、matplotlib 3.11.0、Pillow 12.3.0、h5py 3.16.0、PyYAML 6.0.3、PyWavelets 1.9.0、pyproj 3.7.2、openpyxl 3.1.5、rasterio 1.5.0、fiona 1.10.1、defusedxml 0.7.1。
- GUI：PyQt6 6.11.0、PyQt6-Qt6 6.11.1、PyQt6-Fluent-Widgets 1.11.2、pyqtgraph 0.14.0、PyOpenGL 3.1.10、colorlog 6.12.0。
- 核心精确版本在 `requirements.txt`；`requirements-core.txt` 引用它，GUI 在 `requirements-gui.txt`；与 `pyproject.toml` 同步。开发工具按 `requirements-test-backend.txt`，不要用本机 `pip freeze` 覆盖跨平台依赖声明。
- Windows 打包：构建解释器 Python 3.12.12（3.12 构建不得用早于 3.12.12 的补丁版）；`requirements-windows-build.txt`（PyInstaller 6.22.3、hooks-contrib 2026.8、pip-licenses 5.5.5、cyclonedx-bom 5.5.0），Inno Setup 6.7.3；桌面安装验证额外使用 pywinauto 0.6.9。见 [构建说明](docs/releases/windows-build.md)。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-gui.txt -r requirements-dev.txt
.\.venv\Scripts\python.exe app_qt.py
```

Git Bash / Linux：激活对应 `.venv/Scripts/activate` / `.venv/bin/activate` 后使用：

```bash
python app_qt.py
```

截图默认在系统临时目录 `mygpr_shots/`，可用 `MYGPR_SMOKE_SHOTS_DIR` 覆盖。改动依赖时检查 requirements、`pyproject.toml`、README 与本节是否一致，并运行 `python -m pip check`。

## 当前入口边界

- 项目导入：CSV/TXT/NPY/NPZ/H5/HDF5；厂商二进制底层读取器不等于已接通项目导入向导。格式约定见 [数据格式参考](docs/user/reference/数据格式参考.md)。
- CLI 作业使用显式 `methods`，`recommended_profile` 已移除。
- 设计 SPEC 在 `docs/superpowers/specs/`；当前无根 `SPEC.md`。Windows 打包配方在 `packaging/windows/MyGPR.spec` 和 `MyGPR.iss`，从不可变源码 ref 构建；禁止移动已发布 tag 或夹带工作区文件。

## Hard Rules

- 不在 `main` 上直接提交；功能分支开发，PR 合并。
- 长任务走 controller `run_command`（daemon 线程 + `_XxxCommand`）+ JobBridge，跨线程通知走 pyqtSignal；工作线程与 UI 线程互不越界。
- 大文件用 mmap/分块 I/O；文件写隐藏临时文件后原子替换。
- Windows：只读句柄 `os.fsync` 会失败，统一用 `core/storage_primitives.py` 的 `fsync_file()`。
- 删除任何 `PythonModule`/`scripts` 文件前，先对照 `core/method_registry_metadata.py` 与 `config/schema_catalog.json`。

## Artifact Policy

- 大型原始数据、完整报告输出、GUI 截图不进 Git。
- 需要评审的小证据文件放入 `docs/artifacts/` 随提交一起推送。

## 界面设计与删除语义

- Avoid unnecessary secondary labels and descriptions. Let the layout do the explaining.
- 用布局、层级和控件关系表达用途；仅保留辨认对象、操作后果与异常处理所需的说明。
- 项目、测线、处理成果、空间成果等实际文件的删除采用直接永久删除，不移入应用或系统回收站，也不提供文件删除后的撤销或恢复承诺。提交前明确对象、实际文件范围及依赖影响。
- 删除仅作用于 MyGPR 管理的产物和导入副本。最初导入的源数据及传感器源文件必须保留，不因源文件位于项目目录内而扩大删除范围。
- “关闭视图”“从最近列表移除”“卸载地形”等仅改变界面或引用的操作，保持独立命名，不等同于文件删除；草稿和标注的编辑撤销不受此约束。

## 研发技能路由

按任务使用下列技能；首次应用先读对应 `SKILL.md`，不要求用户每次点名。
安装位置、验证入口和证据标准见 [研发技能工作流](docs/agents/development-skills.md)。

| 任务 | 使用技能 |
| --- | --- |
| PyQt 界面设计、布局与操作流程 | `frontend-design-polish`；实际桌面交互验收时用 `windows-desktop-e2e` |
| 跨页视觉规范、信息层级与组件一致性 | `interface-design`；提取或审计已有设计规范时可选 `design-system`，按主任务选一份流程 |
| 配色、字体、焦点或交互规则专项查询 | `ui-ux-pro-max` 按需检索；PyQt 不套用 Web/mobile 栈与尺寸默认值 |
| GPR 导入、处理算法、参数、异常 B-scan、GUI/CLI 一致性 | `code-context-finder` 定位真实执行链；`python-testing` 编写回归，执行交给 GitHub CI；科学数据约束见研发技能工作流 |
| 缺陷、失败测试、卡顿、串图、异步竞态 | `engineering-feedback-loop`，保留可在 CI 复现的失败信号，先定位再修复 |
| 按钮无反馈、切页状态重置、操作后的最终状态错误 | `click-path-audit` 追踪信号、控制器与异步回调的状态变化 |
| PR 的 GitHub Actions 检查失败 | `gh-fix-ci` 读取失败日志并定位原因，按当前会话授权修复，复核同一提交的 CI |
| 编写或维护 Python 测试 | `python-testing`；桌面端到端操作使用 `windows-desktop-e2e` |
| 跨层接口或较大模块重构 | `codebase-design`，遵循现有架构约束 |

- 每次只加载与当前任务相关的技能；同名/同用途技能选一份，不叠加多个开发流程。
- 用户要求“仅计划/仅设计”时，只交付相应文档，不因技能流程擅自实施。
- 通用技能中的框架示例、固定覆盖率目标、默认参数及旧路径须先核对当前项目；不能直接当成项目事实或新增硬门槛。
- 科学验证看数据和可复现结果；离屏测试、截图、合成数据不能代替真实数据验证或 Windows 桌面验收。
