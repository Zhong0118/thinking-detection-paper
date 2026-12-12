# P01f-A v1　执行与验收

**状态　已批准执行**　｜　基准日 2026-12-12，新加坡时间

批准依据为负责人本线程指令，2026-12-12（新加坡时间），首次执行核验记录于 02:23。授权 P01e 只读复核、M4 缓存验收、P01f-A v1 全部 F1–F12 的 CPU 与现有文本 GPU 评分、统计、汇总回传及报告。新增生成 0 次。

本单覆盖 P01e 的只读验收和方向 A 的 F1–F12，完整派发总计零次新文本生成。只在负责人发送启动提示后，将本单复制为项目 `prompts/P01f_A_v1_执行与验收.md`，在新副本顶部登记真实批准范围、时间和版本。保留包内原件。若同名文件已存在，核对来源并用不覆盖的版本名记录。原有审批不自动覆盖本单。

## 1　先确认同一份历史数据

| 项目 | 预期值 |
|---|---|
| GitHub 仓库 | [Zhong0118/thinking-detection-paper](https://github.com/Zhong0118/thinking-detection-paper/tree/de8deeb44e4ccfa3c7007ab7c03e213e650acd0f) |
| 审查提交 | `de8deeb44e4ccfa3c7007ab7c03e213e650acd0f` |
| 上轮 RID | `A2_20261211T165300Z` |
| 上轮导出 | `export_full_1eb22756e0f84384` |
| Mac 项目 | 从当前工作区确认 `thinking-detection-paper` 项目根目录 |
| school 代码目录 | `~/projects/thinking-detection-paper/` |
| school 数据根 | `/data/zhongxu/thinking-detection-paper/` |
| 上轮 M4 私有源 | 数据根下 `runs/P01e_A_v2/A2_20261211T165300Z/private/m4/` |
| 新批数据 | 数据根下 `runs/P01f_A_v1/<RID>/` |
| Mac 回传 | 项目下 `runs/P01f_A_v1/<RID>/` |

Mac 负责代码和小体积汇总。所有逐题数据、模型与大缓存留在 school。勿复制或打印密钥、原始正文、提纲、思考链及逐人分数。禁止覆盖历史数据和修改历史代码，禁止 git reset、rsync --delete、提交或推送。旧报告仅作诊断依据。不要重新运行 P01e 的生成程序。

### 1.1　Mac 的只读复核

将压缩包解压到单独目录，确认目录内有 SHA256SUMS。以下命令分机器运行。Mac 上在项目根运行，先把 PKG 设置为实际解压目录的绝对路径。所有相对命令都以各自项目根为起点。

```bash
repo="$(git rev-parse --show-toplevel)"
cd "$repo"
git status --short --branch
git rev-parse HEAD
test -f "$PKG/SHA256SUMS"
(cd "$PKG" && shasum -a 256 -c SHA256SUMS)
python3 -B "$PKG/code/p01f/guard.py" --repo "$repo"
RID="F_$(date -u +%Y%m%dT%H%M%SZ)"
ret="$repo/runs/P01f_A_v1/$RID"
test ! -e "$ret" && mkdir -p "$ret"
printf '%s\n' "$RID"
python3 -B "$PKG/reference/p01e_review.py" "$repo" > "$ret/P01e_verified.txt"
diff -u "$PKG/verification/previous_points.txt" "$ret/P01e_verified.txt"
```

RID 只创建一次，后续所有 SSH 会话显式传入并记录。命令必须检查退出码。旧复核脚本使用 Python 3.8+ 标准库。若输出仅有浮点末位或换行差异，先核对实际数值并记录。预期检查 48 个结果文件、15 个代码散列、238 个历史标志、32 格重算 54 项对比。新 HEAD 可含其他修改，先审查所需依赖是否一致。源文件或旧表实质不符时，优先在独立目录取已存在的相同历史版本核验，禁止修改原校验值凑通过。不要把旧输出复制为新实验。

### 1.2　将新代码合入 Mac 并同步

若 `code/p01f` 已存在，先做逐文件比较，保护用户修改。首次新增目录可按下例复制。不要把包中 reference、verification 或提示词同步到实验数据目录。

```bash
test ! -e code/p01f && cp -R "$PKG/code/p01f" code/p01f
diff -ru -x __pycache__ "$PKG/code/p01f" code/p01f
bash -n code/p01f/run_school.sh
ssh school 'cd "$HOME/projects/thinking-detection-paper" && df -h /data/zhongxu/thinking-detection-paper && nvidia-smi'
rsync -avni --exclude __pycache__ code/p01f/ school:projects/thinking-detection-paper/code/p01f/
rsync -avi --exclude __pycache__ code/p01f/ school:projects/thinking-detection-paper/code/p01f/
rsync -avnc --exclude __pycache__ code/p01f/ school:projects/thinking-detection-paper/code/p01f/
```

先看预演，确认远端没有需要保护的差异，最后一行校验内容。再次检查远端目录内有无本包以外的同名模块或测试影响调用。禁止把 school 端历史代码回写 Mac。必要兼容修正仅限本轮新代码，从 Mac 同步，记录原因、改动及测试。不要自行放宽统计口径或改原方案。正式运行后如代码、输入或版本有变，用新 RID 并记录关联。

## 2　school 统一入口

在 school 项目根执行。每个新 shell 都先将 RID 设置为 Mac 建立的同一字符串。勿重新生成。下列要求适用于完整包，若仅批准 CPU，完成第 3 节即直接按第 5 节交付。

```bash
cd "$HOME/projects/thinking-detection-paper"
: "${RID:?set the exact F_ RID from Mac first}"
D=/data/zhongxu/thinking-detection-paper
R="$D/runs/P01f_A_v1/$RID"
S=code/p01f/run_school.sh
test -x "$D/envs/p01/bin/python"
bash -n "$S"
```

入口使用既有 `env.sh --mirror`、离线模型与 p01 环境，不依赖 pandas。缓存强制放在数据盘。进程返回 0 表示该阶段程序完成，75 表示资源忙，5 表示导出不完整。其他非零状态查日志及程序报错。状态文件位于 `$R/state/`，逐阶段日志位于 `$R/logs/`。同一 RID 串行执行，每次由 `run_school.sh` 设置设备。不可用 bash 的简单循环把失败忽略掉。若任务需要脱离 SSH，在确认 check 已建新目录后，使用下例替换某条长命令，前台和后台二选一。

```bash
setsid nohup bash "$S" "$RID" joint > "$R/logs/joint_driver.log" 2>&1 </dev/null &
echo "$!"
bash "$S" "$RID" status
```

后台模式必须继续轮询，核对进程是否仍存活、状态文件与日志更新时间，确认完成后才进入依赖阶段。进程消失而状态仍为 RUNNING 时查退出原因和资源，不能只看 PID。若脚本发出资源忙，等设备空闲再续，不能终止他人的作业。

## 3　CPU 验收与 F1–F7

首次运行可逐条执行，更易区分错误。`cpu` 是 check、m4check、joint 的组合快捷命令，无需再重复运行。

```bash
bash "$S" "$RID" check
bash "$S" "$RID" m4check
bash "$S" "$RID" joint
bash "$S" "$RID" status
bash "$S" "$RID" export-cpu
```

- **check** 核验历史依赖、新代码、软件版本和单测。程序在第一次运行时写入新批次 provenance。若此阶段失败，排除代码或环境问题后再运行模型。
- **m4check** 在 CPU 复核上一轮私有清单、S30、真实链来源、提纲与正文文件键和内容校验、每题配对矩阵。要求 60 题、120 份提纲、120 篇提纲正文、960 条旧评分，全文及归一空白复制各为 0。失败时停用依赖 M4 的步骤，保留独立 joint 和可行的新闻复测。切勿回退到 P01d 失效提纲。
- **joint** 运行 5,000 次分层共享重抽，检查 720 项历史字段对照、599/119/480 的嵌套关系、同一校准的重复计算和人写测试 999/993。详见 11_CPU说明。程序速度和区间宽度均以实际为准。
- **export-cpu** 生成带校验清单的 CPU 快照。完整包继续执行，区间跨零、效果小、反向均不能成为停止尚未完成的对照的理由。若输入对齐或校验失败，暂停相关部分并查明原因，其他可独立分支继续。

## 4　GPU 补打分与 CPU 汇总

不生成任何新文章。先检查 GPU 显存和其他作业，下面采用两张卡 0、1 依次完成配对模型打分。S2 用任一张空闲卡。各阶段独立进程，结束后再加载下一组模型。

```bash
nvidia-smi
bash "$S" "$RID" mechanism 0,1
bash "$S" "$RID" q 0,1
bash "$S" "$RID" l 0,1
bash "$S" "$RID" s2 0
bash "$S" "$RID" summary
bash "$S" "$RID" status
bash "$S" "$RID" export-full
```

上方 `l` 是小写 L。每条结束时核对程序状态和日志。首次读权重会检查散列。若一开始只有一张卡空闲，可先完成 s2。后续 q、l、mechanism 需要两张卡，不得改成并行抢同一张卡。

| 阶段 | 主要内容 | 复核点 |
|---|---|---|
| mechanism | F8、F10、F12 | 复算历史真实链 360 个 M 和 54 个公开均值，补 240 组 B 模型前向，固定正文、目标位置、重叠掩码、随机种子。O−B 与 B−X 相加还原 M。F12 只读 W3 历史漏检 |
| q / l | F9 | 复用 OFF 和 ON100，补 ON100-B、PLAN-A、PLAN-B。每一模型对最多新增 180 次正文评分，另有复刻锚点 |
| s2 | F9 及 F11 | DACTYL 原始 logit，补正文与新闻第二采样三个窗口，合并去重，最多新增 470 次单模型评分，另有复刻锚点 |
| summary | CPU | 只汇总已通过的评分器。检查 included 和实际分母，Q、L 都完成才给出 J_QL。配对差直接在重复内计算 |
| export-full | 验收 | 主流程 check、joint、m4check、mechanism、q、l、s2、summary 共八阶段。news 分支不在正常必跑清单内 |

**恢复原则。** 已完成阶段再次调用先核对输出散列。中断续跑仅复用同版本、同输入、同 RID 的有效缓存。模型复刻误差超限时查清洗、种子、dtype、模型对、padding、分批与版本，禁止自行调整容差。若 q、l、s2 部分失败，先对已成功分支运行 summary，补齐后再次 summary 和 export-full。存在漏表、状态行或 F12 缺失时必须显式说明，程序成功不能代替科学验收。

**仅在 M4 确实不可用或常规 s2 被其阻塞时**，可按下列命令单独完成新闻域 F11。该分支只读取原 P01 与 P01d 的新闻数据及 S2 缓存。普通流程已成功时不需重复。若两条路径都留下结果，只计同一组样本一次。

```bash
bash "$S" "$RID" news 0
bash "$S" "$RID" news-summary
bash "$S" "$RID" export-full
```

## 5　回传及复核

只回传 export 命令明确打印的目录。在 school 的导出目录内运行 `sha256sum -c SHA256SUMS`。在 Mac 端将 EX 设为实际导出的目录名，如 `export_full_动态散列`，不要使用通配符选最新。保留此前的 CPU 快照。以下命令从 Mac 项目根运行。

```bash
: "${EX:?set the exported folder name}"
: "${RID:?set the matched RID}"
ret="$PWD/runs/P01f_A_v1/$RID"
mkdir -p "$ret/$EX"
rsync -avi "school:/data/zhongxu/thinking-detection-paper/runs/P01f_A_v1/$RID/$EX/" "$ret/$EX/"
(cd "$ret/$EX" && shasum -a 256 -c SHA256SUMS)
python3 -B code/p01f/read_results.py "$ret/$EX" > "$ret/重点表_$EX.md"
```

核对远端与本地清单自身的 SHA-256 一致。重点表程序只读汇总，额外核对 9 个旧表推算的 J 值与 F8 的分解恒等式。回传目录内不要再加文件，所有 Markdown 报告放在该目录的上一级。若读取脚本报错，不要使用截断的重点表，定位差异后重建。运行日志、逐题分数、模型文件、私有清单、原始标记及样例均保留在 school。

最后按 02 写 `结果与限制.md` 和 `运行与改动.md`。给负责人返回 RID、真实状态、关键发现、未决项、文件路径和必要的复现命令。不得自行重写 P01/P01d 判定、改变选题或发起新一轮。
