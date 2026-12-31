# Windows 应用内更新发布

安装版在“设置 → 关于与更新”检查更新。自动检查最多每天一次；渠道切换保存后重启生效。下载、安装、稍后、跳过与取消由 WinSparkle 对话框处理。源码运行只提供发布页入口。存在活动任务、未保存标注或设置保存失败时拒绝安装。

Ed25519 更新签名是必需的，无需购买证书。Windows Authenticode 证书是可选项；没有它仍可制作带验签更新的安装包，但 Windows 可能显示未知发布者提示。两种签名解决不同问题，不能互相替代。

## 可选同步正式源码

在 Windows 安装版的“设置 → 关于与更新”中选择独立的本地空目录，或选择此前创建的源码镜像。不能选择开发工作区、安装目录及其子目录。推荐使用较短的路径，例如 `D:\MyGPRSource`。

- “仅同步源码”只获取当前安装版对应的正式源码，保持自动同步开关原状。
- “安装更新后同步正式源码”默认关闭。开启时先同步一次。完整安装或差量升级成功并启动新版本后，若提交发生变化，会在后台自动同步。关闭开关不会删除已有文件。
- 同步期间可以取消。网络或校验失败后可再次点击“仅同步源码”。自动同步开启时，未成功的提交会在下次启动时重试。安装版和上次有效镜像可继续使用。
- `CURRENT.txt` 指向已验证的 `MyGPR-<版本>-<完整提交>` 子目录。切换前保留旧版本。相同快照会先核对文件，无需重复下载。若同名快照有本地修改，请选择其他独立空目录。旧版本可按需自行归档。

源码同步仅支持内置源码摘要的正式构建。旧版与预览版没有可用的摘要时不会同步。运行时从对应 GitHub Release 匿名下载源码 ZIP，无需安装 Git 或提供账号。同步不会执行源码、修改分支或合并本地文件。

构建器从安装版的同一 Git 提交导出 `assets/MyGPR_V<版本>_source.zip`，在构建配置覆盖之前计算文件清单摘要。`_internal/windows-build.json` 随验签的安装包或差量交付，绑定版本、提交、ZIP 字节数、SHA-256 和解包后的文件清单摘要。发布时请原样使用这份 ZIP，核对 `build-provenance.json`、标签和 `release-manifest.json`。运行时只信任安装版内置摘要，远端清单无法替换它。下载和解包上限分别为 64 MiB 和 256 MiB。

## 一次性生成发布密钥

在发布者的 Windows 账户执行，私钥必须位于仓库之外。命令只输出公钥；私钥文件权限限制为当前账户和 SYSTEM，且拒绝覆盖已有密钥。

```powershell
.\.venv\Scripts\python.exe -m scripts.publish_windows_update --generate-key --private-key "$env:USERPROFILE/.mygpr-publisher/windows-ed25519.key"
```

将输出的公钥保存到 `windows-ed25519.pub`，并离线备份私钥。私钥不得进入 Git、发布附件或普通 CI 日志。首轮实现不将私钥上传 GitHub。密钥遗失时，已安装版本无法信任新密钥签名的更新，需人工安装新的信任根版本。

正式公钥现已固定在 `config/windows_updates.json`。构建器默认使用该公钥；`-UpdatePublicKeyFile` 是显式覆盖，空文件会被拒绝。私钥仍只保存在发布者账户的仓库外目录。创建文件与限制权限不等于已经完成离线备份。

## 构建与验收

先提交源码，并把同一提交构建的 wheel 安装到隔离的构建环境。以下 `SourceRef` 使用已经提交的不可变 SHA。完整构建基线见 [Windows 构建](windows-build.md)。

```powershell
./packaging/windows/build.ps1 -Python ./output/windows-build-env/Scripts/python.exe -InnoCompiler 'C:/Program Files (x86)/Inno Setup 6/ISCC.exe' -SourceRef <commit-sha> -OutputRoot output/windows-updater-build -UpdatePublicKeyFile "$env:USERPROFILE/.mygpr-publisher/windows-ed25519.pub"
```

可选 `-CertificateThumbprint <40位证书指纹>`：使用 Windows SDK 的 signtool 签署程序、卸载器和安装器，并验证 Authenticode。没有证书时省略；不降低更新载荷验签要求。`-PreviewFeed <独立HTTPS订阅地址>` 才启用预览渠道。

构建产物记录内置公钥、源码提交、配方哈希和安装包哈希。官方 WinSparkle 归档固定为 0.9.4，SHA-256 为 `6037df37fc263bd1650a1c4949681a9d40ffe991d01f35892a406cb5d103c976`；构建阶段下载并核对，应用运行时不下载 DLL。

首轮升级还需在干净 Windows 账户运行完整安装验收。在原 `verify_install.py` 命令后增加 `--previous-installer <旧安装器.exe>`，先安装旧版，再覆盖新版本并检查设置、项目文件和原始 HDF5 不变。该工具会拒绝覆盖用户已有的注册安装。

安装器不强制终止软件。新安装版持有互斥锁，程序退出前不能覆盖安装。旧依赖只按旧文件清单与内容哈希删除；修改过的文件、未知文件、越界路径和 junction 均保留。正式 v0.11.0 的清理使用从哈希已核验的发布包采集的内置清单；其他没有清单的历史文件只在与该可信清单逐字节匹配时处理。清理后仅移除空父目录。若旧 MyGPR 版本信息目录包含修改过的文件或未知内容，安装在改动前停止，保留旧程序和文件；应选择新的安装目录。清单来源见 [旧包清单](../../packaging/windows/legacy-package-inventory.md)。更新取消或失败时不承诺文件系统回滚，尤其不能把断电恢复视为已验证。

## 签名并准备订阅

使用最终安装包和同次构建的 `build-provenance.json`。脚本先验证安装包哈希及内置公钥与私钥相符，再签名、验签并原子写出文件。

```powershell
.\.venv\Scripts\python.exe -m scripts.publish_windows_update --private-key "$env:USERPROFILE/.mygpr-publisher/windows-ed25519.key" --installer output/windows-updater-build/assets/MyGPR-0.13.0-Windows-x64-Setup.exe --build-manifest output/windows-updater-build/build-provenance.json --version 0.13.0 --url https://github.com/CYberkra/MyGPR/releases/download/v0.13.0/MyGPR-0.13.0-Windows-x64-Setup.exe --notes-url https://github.com/CYberkra/MyGPR/releases/tag/v0.13.0 --channel stable --output output/windows-updater-feed
```

命令不发布任何内容。版本及 URL 必须换成实际新发行版，不能移动已有 tag 或替换已发布安装包。预览版本支持 `aN`、`bN`、`rcN`，必须用 `--channel preview` 和独立 feed。Windows 数值构建号保证同一版本的 alpha < beta < rc < final。

先上传安装包、说明、校验和、构建/验收证据，最后让 `appcast.xml` 可访问。稳定订阅为 `https://github.com/CYberkra/MyGPR/releases/latest/download/appcast.xml`。发布流程须验证该地址实际指向目标正式版；发布预览版时不改变 stable latest。启用不可变 Releases 后也必须在最终发布前备齐附件。

现有未带更新器的版本需要用户手动安装一次。首次线上验收还需覆盖：离线、下载中断、篡改载荷、跳过、取消、活动任务和已安装版本的真实升级。常规 Qt CI、真实签名用例和小型安装器夹具各有边界，不能代替这次验收。

## GitHub 完整安装与更新验收

`MyGPR Windows packages` 从不可变提交构建两个完整应用：正式版本，以及仅供验收的 `a1` 旧版本。后者使用独立 localhost HTTPS 订阅，不得发布给用户。GitHub 使用隔离的 Python 3.13 环境；自行采用 3.12 构建时仍要求补丁版至少 3.12.12。

发布者下载 `windows-package-release` 附件，在本机用仓库外私钥签名。只将公开的安装包签名传给后续验收，私钥不离开本机：

```powershell
gh workflow run focused-regressions.yml --repo CYberkra/MyGPR --ref <feature-branch> -f suite=update_installation -f package_run=<successful-package-run-id> -f installer_signature=<public-ed25519-signature>
```

该入口只在一次性 Windows runner 上运行。它核对来源分支、构建清单、签名及程序源码是否改变。它验证完整 v0.11.0 安装器覆盖升级，以及完整旧版应用经 WinSparkle 的真实 HTTPS 发现、下载、签名验证、退出、安装、重启。还验证离线、已是最新、稍后、跳过状态保存、下载取消、中断和无效签名。程序重启关闭时必须返回退出码 0。

测试创建小型合成 HDF5、真实 MyGPR 项目和处理成果，检查更新后矩阵值及文件哈希不变，设置仍保留。HTTPS 测试证书只进入一次性 runner 的证书存储并在收尾清理；不会修改发布者电脑的证书设置。它证明隔离环境的完整流程，不证明断电恢复、所有 Windows 版本或正式公网订阅已经发布。

参考：[WinSparkle 接入](https://winsparkle.org/guides/getting-started/)、[更新发布](https://winsparkle.org/guides/publishing-updates/)、[回调顺序](https://winsparkle.org/c-api/callbacks/)、[Inno 签名](https://jrsoftware.org/ishelp/topic_setup_signtool.htm)、[GitHub 不可变 Releases](https://docs.github.com/en/code-security/concepts/supply-chain-security/immutable-releases)。

## 文件级增量更新（仅限具备此功能的新构建）

“设置 → 关于与更新 → 检查更新”在后台先读取同一渠道的 appcast。
只有签名、平台、基线版本、已安装文件的逐项 SHA-256 和完整安装包条目均匹配，且差量大小不超过完整包的 60% 时，才提供增量选项。
可直接选择完整安装包或稍后处理。原自动检查仍由 WinSparkle 管理，已发布的 v0.15.1 不具备差量客户端，需先经完整安装取得新版客户端。
没有新增生产订阅地址、信任根或自动发布操作。

### 生成资产

保留同一构建输出中的 `build-provenance.json`、`assets` 和完整的 `dist/MyGPR`。
向上面的签名命令追加 `--delta-from <基线输出>/dist/MyGPR`，可指定最多四个不同基线。
使用历史构建的只读冻结树，不能使用装过或运行过的用户目录。基线和目标须具有相同公钥、x64 架构与 Python 主次版本。
每个 ZIP 文件与完整包同目录托管，URL 按完整安装包 URL 的最后一个路径段替换生成。请使用单独空输出目录，并在发布 appcast 前备齐所引用的 ZIP 和完整包。
命令只写本地文件。构建清单中的 `inventory_sha256` 绑定目标文件清单，签名器会重验完整安装包及两端文件树。

WinSparkle 原始 enclosure 的 Ed25519 签名覆盖完整 EXE。命名空间 `urn:mygpr:windows:delta:1` 中的 `patch` 元素包含独立签名，其内容绑定渠道、版本、平台、两端清单 SHA-256、ZIP 与完整包的 URL、大小、摘要及完整包签名。
ZIP 仅含旧清单、新清单和新增或变动文件。删除项从两个经过认证的清单推导，路径只允许 MyGPR.exe 和 _internal 内的受管文件。
差量按 SHA-256 缓存，暂存下载支持 HTTP Range，服务端返回 200 时从头开始。下载不完整时再次手动检查可重试续传。
验签、下载或匹配失败会交回 WinSparkle 重新检查完整包，完整安装仍需用户确认。

### 中断与修复

下载成功后再次检查活动任务、未保存标注及设置保存结果。正常退出后，独立的 MyGPR-Repair.exe 等待应用互斥锁，
在安装目录同一卷暂存变更文件并备份旧内容，写入 .mygpr-pending，再替换受管文件。全部校验完成后才清除事务标记。
事务中的异常会尝试恢复原文件并回到完整更新。若进程终止，请先关闭所有 MyGPR，保留安装目录的隐藏文件，在安装根目录双击 MyGPR-Repair.exe。
它会重新验证签名、缓存 ZIP 与备份。若文件已被另行修改、ZIP 或备份损坏，程序会停止，请保留原目录并向新目录安装完整版本。
可在离线验收中用 `MyGPR-Repair.exe recover --no-restart` 仅执行恢复。

差量只更新应用受管树，不修改 Inno 的卸载记录、系统软件列表版本或快捷方式。包装结构、安装器任务或注册项改变时应只发布完整包。
在下一次完整安装前，卸载器可能保留差量新增的文件。需要额外空间存放 ZIP、变更文件、备份与修复程序。
文件刷新和原子替换用于处理进程中断，不能保证断电、介质损坏或本地恶意并发写入时的恢复。

### 可重复验收

常规回归在 `updates` 定向工作流内，包含合成文件树、签名篡改、断点、路径与 Qt 按钮测试。
对真实冻结产物，可在临时目录生成一次性密钥，使用同一测试公钥及 `-PreviewFeed https://localhost:18453/appcast.xml`，
按 Windows 构建流程分别生成两个版本，输出为 `output/seed` 与 `output/target`，且为各版本安装对应的 wheel。
使用预览渠道签名命令，将地址设为 `https://localhost:18453/<完整安装包名>`，增加
`--delta-from output/seed/dist/MyGPR --output output/feed`。仅对一次性测试构建操作，不使用生产密钥。
在已安装 Qt、pytest 和 cryptography 的验证环境中设置 `MYGPR_DELTA_QA` 为 output 的绝对路径，
执行 `python -m pytest -s tests/test_windows_delta_frozen.py`。用例只为进程配置临时本机 TLS 信任，在独立副本中运行，
通过真实按钮触发检查和后台进程，自动选择增量，拦截完整安装调用以免写注册表。验收包括损坏包回调、下载、验签、正常替换、主程序替换后中断、重复恢复、目标文件一致性和冻结版 `--package-check`。
完整安装器的真实安装、注册表与 GUI 自动重启仍需前述一次性 Windows runner 验收。

### 正式发布默认规则

从 v0.16.1 开始，每次正式 Windows 构建额外保存经逐文件 SHA-256 核验的冻结归档。GitHub Actions 手动发布构建生成独立的 windows-frozen-release 附件（保存 30 天）；QA 种子不进入正式归档。发布者须在附件过期前下载并验证，再在仓库之外的持久化制品目录至少保留最近三个正式版本的只读归档、构建 SHA 与校验和。不要将冻结归档、QA 种子、用户数据或私钥混入公开发行资产。旧归档清理前须确认对应正式版本仍有完整安装程序及发布记录；不自动删除历史归档。

每次正式发版均以最近两个已发布稳定版本作为候选基线（非按本机安装目录或任意旧版本推断）。先确认对应正式发布的 commit，再校验每份归档；不存在、版本或 ABI 不匹配时记录原因，不构造伪造基线。准备工具使用独立空目录，只展开验证通过的受管文件。

示例（替换版本和 SHA 为实际已核验的正式发布记录）：

    python -m scripts.archive_windows_build verify --archive <archive-dir>/MyGPR-v0.16.1-frozen.zip --version 0.16.1 --commit <exact-release-commit>
    python -m scripts.archive_windows_build baselines --archive-dir <archive-dir> --target-manifest <target-build>/build-provenance.json --previous-release 0.16.1=<v0.16.1-release-commit> --previous-release 0.16.0=<v0.16.0-release-commit> --stage <new-empty-staging-directory>

对输出状态为 ready 的每条 delta_from 路径，在正式签名命令中追加 --delta-from。目标归档在签名前必须校验并完整解包至同一构建根的 dist/MyGPR。仅当增量包不超过完整安装包的 60%、签名和适用性通过验证、实际冻结应用增量升级及失败回退验收完成，才将其纳入稳定 appcast；否则发布已验收完整包，记录未提供差量的具体原因。完整安装程序始终提供，不因差量不可用而阻止已通过完整验收的正式维护版。

每次发布报告列出源/目标版本、提交、归档和包的 SHA-256、完整与增量大小、验收结果、跳过/回退原因。对已有更新功能的旧版本，不要求用户自行选择文件；应用按已验证的匹配条件提供增量或完整包，实际安装仍由用户确认。不得仅凭差量压缩结果或模拟夹具宣称正式差量更新通过。
