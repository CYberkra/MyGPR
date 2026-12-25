# Agent 数据分析与处理方案 M1

状态：现行实现合同，2026-12-10。取代《2026-12-09 Agent 工作台》中“模型选择算法仅属后续阶段”的旧范围说明；不取代其中仍适用的账户隔离原则。

## 1. 目标与边界

用户选择一个已打开项目中的原始测线或处理成果，输入处理目标，点击“分析并生成方案”。MyGPR 在本地只读抽样数据，构造匿名统计摘要，从现有处理注册表生成稳定算法白名单，再通过官方 Kimi Code CLI 请求一次结构化方案。界面展示数据发现、处理步骤、参数、逐条理由、警告和失败原因。

M1 **不执行处理、不提交作业、不写入测线、不自动重试、不保留聊天会话**。方案是待人工审查的建议，不是算法科学有效性的验收结论。

## 2. 隐私与进程约束

- 发给模型的内容仅含用户当次输入的需求、匿名数值摘要、输入摘要摘要值、白名单方法元数据和固定输出合同。
- 不发送项目／测线／成果标识、项目名称、文件路径、坐标、轨迹值、高程值、雷达矩阵、原始逐道数据或日志。
- 坐标和传感器元数据只转换为 `trajectory_available`、`elevation_available` 等布尔特征。
- 使用现有 Kimi Code CLI 无工具桥：固定模型、空临时工作目录、空 Skills、无工具和无子代理；完成后沿用 ACP 会话删除与核实。
- CLI 2.9.1 的 `-p` 参数可能被同一 Windows 用户的进程检查工具看到，因此需求中不应填写秘密；界面需给出简洁提示。
- 点击生成才发起请求；取消、输入变化或页面关闭都会使旧回包失效。

## 3. 本地数据摘要

通过 `ProjectService.read_window()` / `read_artifact_window()` 读取有上限的均匀抽样窗口，不调用 `read_dataset()` 物化完整矩阵。默认最多 1024 个采样点 × 256 道；所有统计明确标记抽样数量和是否覆盖完整网格。

摘要字段：

- `shape`、`dtype`、原始采样数与道数。
- `time_window_ns`、`time_sampling_ns`、`length_m`、`trace_interval_m`、`dielectric_constant`；不可用时为 `null`。
- `analyzed_samples`、`analyzed_traces`、`sampled`、`evaluated_values`。
- `nan_ratio`、`inf_ratio`、`zero_trace_ratio`、`low_energy_trace_ratio`。
- 绝对振幅分位数 `amplitude_abs_p01/p50/p95/p99`，早晚三段能量比、相邻道零滞后归一化相似度、平均背景强度和低频能量比例。
- 轨迹／高程可用性和确定性本地警告。

分位数及能量比仅描述当前抽样窗口，不据此宣称目标识别、处理效果或采集结论。NaN／Inf 在统计时排除；零能量和低能量阈值随摘要说明保留确定性。

## 4. 算法能力目录

M1 只允许注册表中公开、稳定、无需手工选点且能由现有参数校验器验证的白名单方法。首版范围：

- 漂移：`dewow`。
- 背景：`subtracting_average_2D`、`median_background_2D`，同一方案至多一个。
- 频域：`frequency_filter_1d`，无有效时间基准时禁止。
- 去噪：`trace_median_filter`、`trace_savgol_filter`、`gaussian_smoothing`、`running_average_2D`。
- 增益：`energy_decay_gain`、`agcGain`、`amplitude_scale`，同一方案至多一个。

不开放实验算法、偏移、手工零时、手动曲线、裁剪、坏道改写、坐标改写和属性输出。目录记录方法 ID、显示名、类别、成熟度、用途／风险、参数 schema 和适用前置条件。白名单之外的方法一律由本地拒绝，即使模型给出貌似合理的名称。

顺序约束为：漂移 → 背景 → 频域 → 去噪 → 增益。最多 5 步、同类互斥、方法不重复。参数必须严格匹配注册表类型、范围、选项及现有跨字段校验；不能只校验 UI 文案。

## 5. Kimi 请求与方案 JSON

提示词长度在发送前显式检查，禁止静默截断。模型只能返回一个 JSON 对象，不接受 Markdown 围栏、前言、后记或拼接 JSON：

```json
{
  "schema_version": "mygpr.agent_plan.v1",
  "input_digest": "由 MyGPR 提供并原样回显",
  "summary": "对匿名摘要与需求关系的简短说明",
  "steps": [
    {
      "method_id": "dewow",
      "parameters": {"window": 31},
      "reason": "选择该方法及参数的理由"
    }
  ],
  "warnings": ["风险、信息缺口或需人工确认之处"]
}
```

所有字段必填且不允许额外字段。`summary`、每个 `reason` 和 `warnings` 均为有长度上限的字符串。`steps` 可为空，但必须在警告中说明无法形成建议的原因。`input_digest` 由公开摘要和目录内容确定，用于防止串用；本地方案另外绑定项目／测线／成果身份与本地输入版本，公开摘要值不代替本地身份校验。

JSON 解析、白名单、摘要值、文本长度、步骤数、参数、顺序和互斥全部在本地验证。任何错误都使本次方案失败，不自动修复后二次调用模型。

## 6. 前后端接口与状态

- 领域层：输入引用、匿名摘要、方案步骤、处理方案及算法规则。
- 应用层：`AgentPlanService` 负责数据摘要、目录构造、调用规划端口、本地校验和输入绑定；`AgentContextService` 只读枚举已打开项目、测线和成果。
- 基础设施层：Kimi JSON 规划适配器复用官方 CLI 桥。
- UI facade：只返回无 Qt DTO，页面不直接访问核心数据或服务。
- `AgentController` 使用 `BackendController.run_command` 的命令对象；工作线程只处理后端数据，Qt 信号回 UI 线程。请求代数和取消事件防止迟到回包覆盖新输入。
- 页面状态：无项目、未登录、就绪、本地分析中、模型生成中、失败、空方案和方案就绪。切换输入会保留可见旧方案但明确标为“输入已变化，需重新生成”；提交时按新输入重新分析。

## 7. 验收证据

必须分别记录：代码与静态检查、JSON／隐私／参数／取消回归、Windows 桌面空状态和交互、真实测线方案生成、真实数据处理科学效果、GitHub Actions。未执行的项目不能写成已通过。新增 pytest 用例按仓库约定交由 GitHub CI 运行，本机不运行 pytest。
