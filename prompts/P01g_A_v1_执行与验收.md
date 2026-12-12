# P01g-A v1 · 执行与验收

状态为已批准执行。此包独立于仓库，收到负责人执行指令后只把本轮执行单副本记为已批准执行。不要改旧门禁。运行前核对 02 的唯一主分析，保留修改记录和校验清单。

## 1　Mac 端

项目根为 `/Users/zhongxu/Desktop/0-Inbox/1-Projects/aigc_text/thinking-detection-paper`。在仓库外解压，PKG 指向含本文件的完整目录。先记录 git status、HEAD 与时间，不重置用户修改。仓库较新时按文件散列核对，勿强制切分支。确认 code/p01g 和新执行单均未被占用，若已有其他内容先比较并保留。以下命令假设目录未被占用。

```bash
(cd "$PKG" && shasum -a 256 -c SHA256SUMS)
python3 -B "$PKG/review_f.py" "$PWD"
python3 -B code/p01f/guard.py --repo "$PWD"
mkdir -p code/p01g
rsync -avi "$PKG/kit/" code/p01g/
cp -n "$PKG/03_执行与验收.md" prompts/P01g_A_v1_执行与验收.md
rsync -avni --exclude __pycache__ code/p01g/ school:projects/thinking-detection-paper/code/p01g/
rsync -avi --exclude __pycache__ code/p01g/ school:projects/thinking-detection-paper/code/p01g/
rsync -avnc --exclude __pycache__ code/p01g/ school:projects/thinking-detection-paper/code/p01g/
```

只把新执行单副本中的第一行状态更新为“已批准执行”，随副本保存 02 的完整内容和散列。Mac 代码为准，禁止 --delete、改历史、git push。实际 PID、版本、起止、种子、依赖散列和必要改动都记入新 RID。不要输出环境变量全集或访问令牌。

## 2　school 端顺序

通过 SSH 进入 `~/projects/thinking-detection-paper`，存储根仅用 `/data/zhongxu/thinking-detection-paper`。先验证 env.sh、已有环境、两个模型及 Base 权重、历史输入、P01f private/visible 和最终导出目录都可读。脚本设置缓存、禁止联网和根分区缓存写入。禁止新建全局环境。新 RID 用 UTC，日志报告另标新加坡日期。建议逐条检查退出码，勿把以下片段无条件一次粘贴到不带失败停止的 shell。

```bash
set -e
rid=G_$(date -u +%Y%m%dT%H%M%SZ)
s=code/p01g/school.sh
r=/data/zhongxu/thinking-detection-paper/runs/P01g_A_v1/$rid
test ! -e "$r"
echo "$rid"
bash "$s" "$rid" check
bash "$s" "$rid" joint
bash "$s" "$rid" f9
bash "$s" "$rid" split
bash "$s" "$rid" lock
```

- check 运行本包 18 项合成及接口测试。joint 在 CPU 上用 P01f.joint 的真实缓存复算，必须有 g0_audit.json 的 verified，off90 的散列匹配。若 F1 锚点不符先修复读取或环境问题，保留差异并查因，禁止放宽容差。
- f9 用 visible.acquire 只读校验，59 题 223 行乘 3 个数值共 669 个锚点，另出 60 题。若仅缺支线缓存，单独记录原因后手动从 split 继续，不能为了补它调用 GPU。若涉及主线共享输入损坏先查明。
- split 读取旧 JSONL 及 train.csv，写入 private/split.jsonl 和 private/split_manifest.json，仅报告 split_counts.csv。检查每组人数、重复分组、来源 ID、用户消息没有人写答案。抽查题目明显为空或泄题要在生成前报告，不能按分数选题。lock 检查实际 F 版本，冻结本轮脚本和输入签名。正式运行期间修改协议或代码会拒绝复用旧 RID。
- joint、f9 属于排他写入。重连时不要重复调用已成功阶段。脚本只接受新的 G_YYYYMMDDTHHMMSSZ 路径。若中断，先对照日志和已有文件再恢复，不用相同名字覆盖不完整产物。

## 3　GPU 阶段

先检查可用物理卡，单卡可指定 0 或 1，双卡固定 0,1。忙时等待，不占用其他作业的卡，不终止任何已有任务。每阶段会用锁，按顺序运行。长任务保持 SSH 会话或用已有 tmux，私有日志写入同 RID 的 private。控制台只报状态、耗时和本地日志位置。

```bash
bash "$s" "$rid" warm_Q 0
bash "$s" "$rid" warm_S 1
```

查看 report/warm_Q.json 与 warm_S.json 的 passed 并核查预热模板和可见正文。如 Q 失败，保留证据查因。S 的质量未达标且生成记录完整时，跳过下方 formal_S 与 score_S。S 的私人缓存或环境缺失属于工程故障，不能伪造质量失败。两者通过时按下列顺序运行。

```bash
bash "$s" "$rid" formal_Q 0
bash "$s" "$rid" formal_S 1
bash "$s" "$rid" score_Q 0,1
bash "$s" "$rid" score_L 0,1
bash "$s" "$rid" score_S 0
bash "$s" "$rid" analysis
```

每次生成只传 user、模板和种子，图谱与统计分开。正式不删空链、不替换短文或截断题。生成缓存命中先复核 token。已有技术中断时保持相同种子和批次，不做选择性重采样。若仅 score_S 失败而 Q、L 分数完好，运行 `bash "$s" "$rid" primary` 可先导出预定 Q 主结果，修复技术失败后再执行 analysis。S 预热质量不达标时 analysis 会产出 Q_available 单支。

## 4　验收与回传

仅允许从 report/ 回传下列经过内容审查的汇总。每份 CSV/JSON/TSV 先检查无 qid、原文、问题、逐题分数、隐藏链、token 序列、密钥或个人路径。锁文件中只含相对文件名和散列。原始日志不能回传。对确实存在且通过白名单的文件单独建立 export 目录，生成 SHA256SUMS。通过 rsync 从 school 把该导出目录传至 Mac `runs/P01g_A_v1/<RID>/`，在两端核对清单与每项内容。

| 文件 | 验收意义 |
|---|---|
| g0_audit.json、g0_anchors.json、g0_cells.csv、g0_contrasts.csv、g0_f9.csv | 旧题复刻、工作点直接差与 59/60 分析，F9 缺失须单独写原因 |
| split_counts.csv、lock.json、stage_times.tsv | 去重、冻结、起止时间与失败记录 |
| warm_Q/S.json、formal_Q/S.json、score_Q/L/S.json | 实际阶段各一份，含可见正文质量、锚点和计数。Q/L/S 表示独立文件名 |
| Q_available 或 QS_common 前缀的 _samples.csv、_cells.csv、_analysis.csv | 分母，原始误报数、跨阈数、IQR，分库与等权区间 |
| analysis_status.json 或 primary_status.json | 实际完成范围。不能把完成状态写成科学判定 |

先读 Q_available_analysis.csv 中唯一 primary=1 的行，再核对等权 G 和每库四格。另列同一题的两个算法逐题降分概率、旧 OFF90 迁移前后 J 与 H_Q 的直接差、各格新 OFF 和人写误报。QS_common 先列 2×3×2 全部绝对率，再列 Q 与 S 的直接差和双向对角结果。检查 FPR 每格 FP/n、固定阈值区间及重抽区间，百分数与百分点分开。现场若发现技术问题，可在授权范围内修复本轮代码并补回归，但必须保存原失败、根因与散列，不能按结果调指标、筛选样本或更改种子。记录一切缺失、重放和实际调用。

最后只新增本轮 `结果与限制.md`、`运行与改动.md` 和汇总导出。前者按 02 的决策表回答，后者报告各阶段、物理 GPU 数、卡时、版本、命令、散列、重试和未完成项。若已接触新结果，改变科学设计必须另立探索轮，禁止沿用本轮主检验名义。


---

以下为 02 原文，派发前的状态保留。SHA-256 `78708c0279d17a184d709d700e6e492d8ec5f30699fa771fcdf19b031eb2919d`

# P01g-A v1 · 固定方案与判读

状态为待负责人派发。建议在新生成开始前登记本方案、代码、数据划分、阈值和时间戳的散列。当前方案不使用新的部署方法，不修改原 D01 或 A1。所有判据均为本轮建议，未得到新数据验证。

## 科学问题和先后顺序

1. **同域新生成复验。** 对从未在 P01 主实验生成过的题，能否复现 Qwen 生成时，Fast 与 LAPD 对 Qwen 相对 Llama 评分器的反应差。唯一主量为 `Q_available / equal / fpr1 / Q_J_QL`。
2. **跨阈解释。** 旧题关闭思考时的检出基线不同，会不会解释一部分差异。预测固定旧 OFF 约 90% 的诊断阈值后，新题的 Q_J_QL 和 Q_H_Q 较 1% 主口径缩小。先检查新题 OFF 四格是否确有靠拢。若未靠拢、甚至开叉，诊断不充分。同步呈现每格实际 FPR，任何情况下都不把诊断阈值当成低误报部署表现。
3. **第二生成家族。** 保持评分器 Q、L 不动，考察换用 SmolLM3 后差异还在不在。加入 S 评分模型对，检验效应是否跟着生成家族移动。所有次指标按探索性报告。

## G0 · 不生成新文本

从 F 原始缓存恢复相同的重抽顺序。核对 F1、F4 两个模板、F5、720 项历史字段和输入清单。计算 J(0.5%)−J(1%)、两模板下外部参照差的直接差、两组 H。旧题分库分格 OFF 的 10% 分位数以线性插值一次冻结。G0 中对齐 OFF 的重抽在旧题内部拟合并评估，只有 G1 使用冻结值做新题外推。

F9 原五篇 59 题须复刻。四篇 60 题作为另一个敏感性分析，优先给出各检测器、两算法 G、J 和 HC3−RAID 的直接配对区间。不得更换随机种子或增加重抽直至区间过零。它不决定 G1 去留。

## G1 · 数据与质量检查

- RAID news、books、wiki 各 40 道正式和 4 道预热，HC3-ELI5 为 120 道正式和 12 道预热。各生成器重用相同 240+24 道。正式只有 OFF 和 ON100，每题每模式生成一次。两家都放行时共 96 次预热与 960 次正式生成，最多 2,880 次新正文模型对评分和 24 次人写锚点。卡时以实测为准，不能拿 F 的零生成耗时外推。
- 原先剩余合格人写已分配到校准或测试。根据 `g_split.py`，从旧校准池按题号、归一标题、来源、正文与 W150 归一哈希做连通分组。排除旧 test、warm、replacements、smoke 涉及的组，保留人写测试优先，其余组最多保留一条，按固定 SHA-256 顺序抽新题。仅 user 交给生成器，去掉新题后重估阈值，原人写测试去重后仅用于评估。校准与人写测试不得互串。保留真实样本量和每项排除数。标题和文本近义改写未被保证消除。
- 这是历史人写来源上的前瞻生成复验。历史校准人写用过，旧人写测试的表现也曾被看到。后续强外推需要另一个未介入设计的来源和全新的纯人写校准、测试。历史结果属于旧数据探索，禁止和新题合并后只报总效应。
- Q 沿用 P01 的 Qwen3-8B，S 使用 SmolLM3-3B 的默认聊天模板并固定 P01e 的日期替换。分别通过各自的 enable_thinking 开关控制。检查模板差异，保存哈希和触发方式。按 [Smol 官方模板](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/blob/main/chat_template.jinja)，默认模式还影响系统指令，结论限于该开关协议。Q、S 都沿用 0.6、top-p 0.95、top-k 20 和既有约 400 词写作要求，OFF/ON 上限 1,024/8,192 token。每家族内固定推理后端，标记家族间其他差异。
- 建议的预热质量判据独立于检测结果。每个生成器、每库、每模式 12 题至少 11 题正常结束、边界可解析且正文满足 W150，正文泄漏思考标签为零。ON 每库至少 10/12 有格式正确的文字链。人工抽检只看预热和模板，不能用正式分数选模板。Q 失败则冻结主线并查接口。S 质量未达标时保留诊断，只做 Q。禁止不断换题、换模板或重试直至过线。
- 正式阶段不按链是否有字筛题，保留闭合空白链的合格正文。全量列明所有分配数、未自然结束、标记异常、短文、有效文字链比例。主分析限 Q 两模式都有合格正文的配对题，单独报告两臂缺失率。双生成比较限两家四篇都合格的共同题。缺失可能形成选择偏差。若任何正式库配对保留率低于 90%，或 ON 每库有效链率低于 80%，照常报告，对该分支只作协议观察，避免强模式推断。这两个数为本轮质量警示线。

## 指标与统计

P0 仅正文前 150 个空白分词的词，沿用 text_ops.clean 与 window。评分模型对的 Base 和 Instruct 分词应相同，前缀为空，从第 2 个正文 token 开始。调用 `m2_templates.Pair.forward/stats`，每对前向同时得到 LAPD 和配对 Fast。沿用 `p01d-paired` 的评分种子规则。保留连续分数。与原 P01 的 W1 单模型统计分开。

- Δ(g,s,a) 为固定生成器 g、评分器 s 和算法 a 的 TPR(ON)−TPR(OFF)。H(g,s)=ΔFast−ΔLAPD，G(g,a,Q:L)=Δ(g,Q,a)−Δ(g,L,a)，J(g,Q:L)=H(g,Q)−H(g,L)=G_Fast−G_LAPD。J 是多重差，不能替代四个绝对检出率。报告每格的 OFF、ON、Δ、转漏检、反向转检、FP/人写总数和 FPR。
- 1% 主阈值逐库、逐格由本轮人写校准的 99% 线性分位数确定，严格大于阈值判阳性。OFF 和 ON 使用相同阈值。RAID 内按抽入题数汇总，两个库各占一半。各库按域分层，对题、人写校准、人写测试分别重抽 5,000 次。题目索引在模式、模型、算法间共用，重抽中重新估计校准阈值。同一份重抽内直接做差。区间为逐项百分位 95%，人写另给固定阈值下的二项精确区间作为参照，分层抽样时需说明该区间是近似描述。旧 OFF90 诊断阈值条件固定。
- 0.5% FPR、完整 AUROC、按测试人写计算 ROC 在 0–1% 内的平均 TPR、跨阈比例、IQR 移动均属次指标。另报 P(ON 分数低于 OFF)+0.5P(同分)，这对严格递增变换不敏感。在新题也比较 Q-Fast 与 Q-LAPD 逐题降分概率的直接差。
- Smol 迁移先看 `QS_common` 中 Q_J_QL、S_J_QL 及 Q_minus_S_J_QL。再看 Q_J_QS、S_J_SQ、S_J_SL 和 K_diagonal=(Q_J_QS+S_J_SQ)/2。K 单独为正不足以证明同源效应。S 生成行套用 Q 的旧 OFF90 只列作迁移诊断，不能称已对齐 S 的 OFF。

## 结果出来后的决策

| 预先指定的观察 | 下一步 |
|---|---|
| 主 J 区间完全在零上方、两库点估计均正，四格显示 LAPD-Q 下降和 G_LAPD 负向 | 记为定向与基本模式复验成功。评估实际损失、受影响组合及不确定性，推进全新来源。 |
| 主 J 区间全正，但正效应由另一格主导或单库反向 | 只承认交互复现，收窄解释，逐格展示不同路径。 |
| 主 J 区间含零 | 未决。保留原样报告，先看区间宽度、天花板和质量。不要换到次工作点宣布成功。 |
| 主 J 区间在零下方，或区间上限已排除研究者事先关心的大效应 | 降低当前主张优先级。保存条件性案例，重新评估 B 的独立人写校准和定位基线。 |
| 新题 OFF 被拉近，且 old_Q_off90_minus_fpr1 的 Q_J_QL、Q_H_Q 都为负 | 解释与基线裕度有关。若区间跨零，记作方向线索。重新设阈值会改变 FPR，不能量化因果贡献率。 |
| 双向原配相对交叉都为正，且实际绝对率有解释空间 | 值得加第三家族，检验同源规律。若只有 Q 行成立，写成具体生成器与评分器组合的边界。 |

240 题是有界复验预算。机械沿用 F1 半区间宽 5.10 pp 按题数平方根缩放，粗略为 8.1 pp。人写阈值不确定性、组内异质性和生成器差异都可能改变精度，此数不能当成功效保证。5 pp、10 pp、15 pp 可作为量级参照，完整报告区间包含和排除了什么，不能看完结果挑一档作为通过线。

若复验成功，后续只优先投入一个未参与设计的新来源和事前冻结的失败预测。若决定重启思考特异性研究，另开协议，对相同正文交叉提供同题或异题前缀，匹配角色、引导语、长度与正文重合，并将可见正文检出和前缀评分分列。G 不做提纲扩样、温度网格、SAE、外部 API、训练或 B 的 GPU 任务。

