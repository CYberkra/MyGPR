# CDUT-UavGPR 平台对接说明

核查日期：2026-12-09。本文区分当前 MyGPR 源码能力与主仓库参考快照；待对齐事项只在各自注明的范围内成立。
主仓库文件协议历史参考快照：1.1.15 [`104bcda`](https://github.com/MuseLinn/CDUT-UavGPR-Controller/commit/104bcda638629a8e41f678a690f8c3587b8ba528)。
当前总平台发行参考：[v1.1.19 说明](https://github.com/MuseLinn/CDUT-UavGPR-Controller/blob/8bd0f8e8fe7b6af0da7d5ff0a1712c5bcec72f1a/docs/releases/1.1.19.md)，内置 MyGPR v0.13.0（发行提交 `b6bcef4`）；发布记录包含统一安装包布局、MyGPR 版本/来源和 CDUT HDF5 样本核验，未覆盖真实设备采集。

## 2026-12-04 实时对接实现

总平台 v1.1.19 发布说明记录采集页「处理最新数据」可在同一轮采集中打开内置 MyGPR。MyGPR 通过 `--live-session` 读取本机已提交的暂存会话；TCP 接收和正式采集文件仍由采集端管理。会话协议见
[CDUT 采集中实时处理](../superpowers/specs/2026-12-04-cdut-live-acquisition.md)。
发布记录验证了统一安装包布局、MyGPR 版本/来源和一个 CDUT HDF5 样本；真实仪器数据和现场实时链路仍未验证。下文标注为 1.1.15 的内容是历史参考快照。

## 组件定位

MyGPR 面向无人机探地雷达实测项目，组织项目与测线、数据质控和处理、成像解释、空间成果与报告。
主要数据来源是 CDUT-UavGPR 采集链路，同时保留本仓库已经支持的其他数据入口。

| 组件 | 维护位置 | 职责与当前边界 |
| --- | --- | --- |
| 采集控制与机载服务 | [CDUT-UavGPR-Controller](https://github.com/MuseLinn/CDUT-UavGPR-Controller) | VNA/SFCW 控制、RTK/姿态/高度传感器、本地存储、远程控制与 A-Scan 传输 |
| 处理工作台与无头后端 | [MyGPR](https://github.com/CYberkra/MyGPR) | 完成文件导入与预检、处理成像、解释和成果交付；另有读取本地暂存会话的实时窗口，不直接接收父仓库 TCP 数据 |
| 总平台启动与发行 | 主仓库 `launcher.py`、子模块及统一安装器 | v1.1.19 已发布内置 MyGPR v0.13.0 的统一包并记录发布级安装核验；真实设备采集仍待验证 |

主仓库以 `MyGPR/` Git 子模块固定处理端提交。主仓库具有的硬件控制或通信功能，须与 MyGPR 中
实际实现的入口分别核验；本仓库 `mygpr/application/acquisition` 服务的存在不代表已接通 VNA 现场采集。

## 数据对接与语义

生产端协议见 [主仓库数据格式与通信协议](https://github.com/MuseLinn/CDUT-UavGPR-Controller/blob/104bcda638629a8e41f678a690f8c3587b8ba528/docs/data_format_and_protocol.md)。
MyGPR 当前可读 schema 以 [数据格式参考](../user/reference/数据格式参考.md) 和
[`core/acquisition_hdf5.py`](../../core/acquisition_hdf5.py) 为准。

- 主仓库输出堆叠 CSV、采集 HDF5，以及部分采集路径的复数 S21 sidecar。
  MyGPR 采集 HDF5 范围现包括带 `real` / `mag` / `magnitude` / `fdata` 标记的已完成文件；
  不以扩展名相同推定全部生产端变体兼容。
- `/traces` 的道×采样点布局需要转为 MyGPR 的采样点×道布局；时窗、存储分量、
  逐道经纬度/海拔/高度及缺失值均属于数据语义。缺少测距或传感器值时保留未知状态。
- 逐道原始 HWT 姿态/加速度/角速度、`timestamp_ms` 和整数 `trace_id` 一并读取并映射到处理接口；
  模拟标记和测次 UUID 保留。已有正式同步结果仍优先，原始快照不等于完成外参标定或运动补偿。
- 时域实部、幅值包络、VNA 显示采样 `fdata` 和频域复数 S21 分别处理。
  S21 离线重算还需测次对应的频率轴与变换配置。1.1.11 SFCW 路径现另有 `.sfcw.json`（原 ICZT 参数和 UUID）及 `.s21.jsonl`（原频谱/快照）；MyGPR 本轮只读配置并保留日志，不提供原频谱重算入口。
- 生产端协议将机载文件作为成像事实源；地面文件供备份与实时显示。
  同一布局或逐道元数据推送不证明两端文件逐字节相同，处理前需核对完整性和测次来源。

## 完成文件兼容与协议核对基线

以下完成文件判断以 1.1.15 协议参考和对应夹具为基线；它们不构成总平台统一安装或实机采集验收：

- H5 `/markers` schema1 与 CSV `*_markers.json` schema1 保留开始／一般／结束类型、标签、时间和位置。`trace_no` 是原文件内1基道序，不是 `trace_meta/trace_id`。旧 JSON 缺类型按一般标记读取。无 `data_file` 的分散采集标记不能关联到单道文件，本轮不猜测关联。
- 原始数据预览用小旗标和悬停文字显示标记；最多显示前200个，完整记录均保存。缩略图横向位置为显示近似，精确道号见悬停文字。处理成果的原标记只作为输入溯源保留，不投影到裁剪／重采样后的当前道序。
- CSV `.session.json` 校验 schema、确切文件名、非零UUID与已提交道数；`.meta.jsonl` 逐道校验唯一文件行号、同测次UUID和小端float32波形CRC。拒绝缺行、重复行、不匹配或未完成的绑定文件，不自动修复采集日志。无session的完整旧日志可校验CRC并标为 `crc_verified_unbound`，不宣称具有测次身份绑定。
- 原始整数 `trace_id`（包括0和不连续ID）、14个传感器字段及采集 `timestamp_ms` 保留；不以帧发送时间替代采集时间。新日志中的 `alt` 是平台海拔，不再次叠加 `height`。缺失值保留为null／NaN，无有效定位时不造零轨迹。
- 无逐道日志的本地CSV只验证波形和标记，不宣称完整导航兼容：文件没有生产器版本／列角色声明，第三列继续使用旧地表高程加高度的解释，并在预检和元数据中标为未确认。1.1.15本地写入器实际写平台海拔，此默认解释可能偏高，使用空间结果前必须另行确认；不能仅凭marker schema1替换历史文件语义。无日志文件无法恢复未存储的原始道ID、姿态和采集时间。
- 标记JSON仅有 `data_file` 文件名关联，没有UUID／CRC绑定；保存来源SHA256供追溯，不宣称证明同测次。多个文件同时明确指向同一数据文件时拒绝猜测；同目录最多扫描128个标记文件，每文件1MiB／10000标记上限。
- 项目复制源文件时一并保留相关伴随文件，替换时清除旧测次伴随并支持事务回滚；外部引用导入不改源目录。预检只查头、会话与小型标记，完整CSV CRC校验在后台导入时执行。
- CSV仍沿用既有含末点时间轴解释，不能当成仪器端点独立校验。0时窗标记未知，按样点预览和自动分窗。显示手动增益不再次施加到保存的波形。S21日志仍只保留，不重算。

验证范围是协议夹具和该提交实际三个写入器生成的合成数据，未新增实机采集验证。

| 项目 | 当前事实 | 后续验证要求 |
| --- | --- | --- |
| `fdata` 和历史 HDF5 | MyGPR 可读取显式 `fdata` 并保留显示采样语义；新增 `mag` 幅值标签兼容，缺分量标记仍拒绝 | 已有 1.1.10 合成生产文件验证；1.1.11 维护记录见下文，真实野外文件及仪器显示轴仍需核对 |
| 时间轴端点 | 显式布尔属性 `time_axis_endpoint=true` 或经同测次验证的 1.1.11 SFCW 配置采用 `window/(N-1)`；两者冲突拒绝。无证据时仍沿用 `window/N` 并提示 | 地面备份可能没有原配置，应保留机载 companion；处理端不回写源文件，也不因 `input_domain=frequency` 对已变换矩阵再次 ICZT |
| 实时接收与处理 | 采集端负责 TCP A-Scan 接收、正式落盘和断点补传；MyGPR 的 `--live-session` 窗口读取 `cdut.mygpr.live.v2` 本机提交会话，并与普通已完成文件导入分开 | v1.1.19 已记录发布包布局和版本核验；仍需使用真实设备验证现场数据流、实时窗口和处理行为；MyGPR 不接管 TCP 或正式存储 |
| 原始 S21 与溯源 | 1.1.11 SFCW 自治路径保存原频谱和完整 ICZT 配置；H5 主矩阵仍是所选时域分量，旧路径能力不变 | MyGPR 保留两类 companion，配置按 UUID/轴/分量核对；S21 日志仅标为存在但未校验，不宣称原始频谱、标定或实机验证已经完成 |

这些是协议核对事项，不构成新的功能验收结论或已排期实施承诺。

## 发行与启动入口

采集页「处理最新数据」的 `--live-session` 路径与总平台独立处理端启动按钮分开：前者打开当前测次的项目外实时窗口，后者启动常规 MyGPR 工作台。总平台主分支源码（核对提交 [`8bd0f8e`](https://github.com/MuseLinn/CDUT-UavGPR-Controller/tree/8bd0f8e8fe7b6af0da7d5ff0a1712c5bcec72f1a)）中，`_launch_gpr` 调用 `_launch_component(..., 'MyGPR/app_qt.py')`；冻结环境按 `gpr/MyGPR.exe`、`gpr/GPR_GUI.exe`、`GPR_GUI/MyGPR.exe`、`GPR_GUI/GPR_GUI.exe` 顺序查找，再回退到源码脚本。1.1.15 参考快照仍是旧的 `GPR_GUI/GPR_GUI.exe` 路径，不能代表当前启动器实现。

当前独立发行版为 `MyGPR-0.13.0-Windows-x64-Setup.exe`，安装处理端 `MyGPR.exe`；发行细节见 [v0.13.0 说明](../releases/v0.13.0.md)。
源码入口仍为 `app_qt.py`；Python 包还提供 `mygpr` / `mygpr-batch` 命令。

后续总平台版本仍须固定 MyGPR 子模块提交并重新核对安装器清单、启动路径与样本导入。v1.1.19 的发布核验不自动覆盖后续版本，也不证明现场采集链路或所有方法的科学适用性。两仓库的依赖声明分别维护，不直接互相覆盖。
1.1.15 历史参考快照的 README 声明 Python 3.10；本仓库源码支持 Python 3.12–3.13，不能把该旧快照的解释器要求套用于当前发布版。独立 Windows 包内置 Python，构建和验证方法见 [Windows 构建说明](../releases/windows-build.md)。
