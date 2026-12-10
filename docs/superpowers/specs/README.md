# 设计规格与现行合同索引

本索引按 v0.13.0 区分现行合同和历史设计。发行与安装验证见 [v0.13.0 说明](../../releases/v0.13.0.md)。

## 现行实现与合同

| 范围 | 入口 |
| --- | --- |
| 工作台六页导航、Agent 连接入口、B-scan 标签、成果续算与菜单 | [2026-10-16 现行合同](2026-10-16-workbench-redesign.md) |
| 项目启动区、搜索和固定最近项目 | [启动页设计](2026-11-04-startup-page-design.md)、[工作台速览](../../../GUI_README.md) |
| 项目、测线、处理成果和空间成果永久删除 | [删除设计](2026-11-04-deletion-interaction-design.md)、[用户指南](../../user/用户指南.md#6-备份恢复与数据安全) |
| Windows 安装版验签更新 | [应用内更新设计](2026-11-05-application-updates-design.md)、[发布流程](../../releases/application-updates.md) |
| 架构、线程与文件写入约束 | [CLAUDE.md](../../../CLAUDE.md)、[AGENTS.md](../../../AGENTS.md) |
| 当前能力与安装依赖 | [CURRENT_STATE.md](../../../CURRENT_STATE.md)、[README.md](../../../README.md) |
| Agent 只读数据分析与结构化处理方案 M1 | [2026-12-10 现行合同](2026-12-10-agent-analysis-plan-m1.md)：不执行处理作业，真实数据科学效果仍待验收 |
| 后端 API | [API 说明](../../architecture/BACKEND_API_V1.md)、`config/backend_api_v1.json` |
| 项目数据与持久化 | [Hybrid Store](../../developer/HYBRID_PROJECT_STORE_V1.md)、[数据协议](../../developer/project_data_contract.md) |
| CDUT 采集中实时处理 | [会话和处理合同](2026-12-04-cdut-live-acquisition.md)：总平台 v1.1.19 已集成并记录发布包核验；实机采集仍待验证 |
| 输入格式与采集 HDF5 | [格式参考](../../user/reference/数据格式参考.md) |
| 点标记、事件区间与显式选道 | [实现合同](2026-11-11-marker-event-contract.md)、[使用指南](../../user/how-to/标记与事件区间.md) |
| 质量检查与证据范围 | [测试策略](../../developer/TESTING_STRATEGY.md) |

## 保存的设计记录

- [2026-12-09 MyGPR Agent 工作台与首期任务设计](2026-12-09-agent-workspace-design.md)（历史设计稿；只读方案 M1 的范围修订见上方现行合同，仍不接入任务执行）。
- [Agent 订阅连接预验证](../plans/2026-12-09-agent-subscription-validation.md)（Kimi CLI 桥接、本地 session 清理、独立登录 UI 与真实 OAuth 均已验证；页面连接状态仍不证明 token 未过期或服务可达）。
- [2026-11-12 设置、菜单与弹层整理方案](2026-11-12-command-surfaces-design.md)（按当时七页基线形成的历史设计稿；当前路由见上方工作台合同）。
- [2026-10-17 全软件美术重置提案](2026-10-17-visual-redesign-proposal.md)（已暂缓的历史草案，未成为现行合同，未据此验收产品）。
- 2026-11 实施记录：[应用内更新](../plans/2026-11-05-application-updates.md)、[永久删除](../plans/2026-11-05-permanent-deletion.md)、[启动页](../plans/2026-11-04-startup-page.md)。其中的进度描述是当时快照。
- [2026-09-03 工程化路线图](2026-09-03-engineering-roadmap.md)：分阶段决策与当时状态；未完成项需按当前代码重新核查。
- [2026-09-06 反卷积 / Inverse-Q](2026-09-06-deconv-inverseq-design.md)。
- [2026-09-06 幅度 C-scan](2026-09-06-phase4-amplitude-cscan-design.md)。
- [2026-09-15 ML 自动处理](2026-09-15-ml-autoprocess-design.md)：设计需求，不是训练或发布验收证明。
- [2026-07-03 三页设计](2026-07-03-three-page-redesign-design.md)、[7 月交接](HANDOFF.md)及同目录 7 月评审文件：历史 UI 方案；当前工作台合同见上表。

## `.spec` 打包文件

当前没有根目录 `SPEC.md`。旧 PyInstaller `gpr_gui.spec` 在 `a9fb92ef`（2026-07-31）清理时删除；查看原件：

```bash
git show a9fb92ef^:gpr_gui.spec
```

旧 spec 引用了已不存在的主题和启动资源，不应直接还原。现行配方为
[packaging/windows/MyGPR.spec](../../../packaging/windows/MyGPR.spec)，配合 Inno Setup；
重建和安装验收见 [Windows 构建说明](../../releases/windows-build.md)。打包 `.spec` 与设计规格是不同文件。
