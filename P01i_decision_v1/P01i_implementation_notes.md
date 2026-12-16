# P01i 有界决策实验：缓存、表示与检测器实现设计

这是 `P01i_execution_v1.md` 的数据与 GPU 实现附录；范围及调度以主执行单为准。本文件不单独授权追加范围。审查基于 H1 快照 `fb77bd368338eaecf508042bed03b5119e27bc72`，以及项目已有 P01/P01d 检测入口。此次只读审查未访问 school、未运行 GPU、未修改仓库。Codex 执行时须核对相关源文件及模型散列；如接口已变化，报告差异，不能默默换协议。

## 0. 冻结范围与唯一运行矩阵

**新增文本生成次数必须为 0。** 只处理 H1 已完成的 SE 输出；不新增模型家族、来源、解码条件、W100/W300/全长矩阵、训练或激活函数变体。本轮不自动启用 mdok、商业 API、Judge 或其他替代检测器。

| 表示 / 阶段 | 生成器与已有正文 | 评分器 |
|---|---|---|
| R0 历史复刻 | Q/S 的 natural-1、bridge-1、natural-2，OFF/ON | 现有 H1 缓存，保持原口径 |
| raw、clean 的表示诊断 | Q/S 各自 natural-1 与 bridge-1 的 OFF/ON 四正文 | 每个生成器的同家族评分对＋Llama 对；Q 用 Q/L，S 用 S/L |
| flat 主分析 | Q/S 各自上述四正文 | Q/L/S 全三评分对 |
| natural-2 复采一致性检查 | Q/S 的 natural-2 OFF/ON | **仅预先指定的 flat**，Q/L/S 全三评分对 |
| 其他检测范式 | Q/S 各自六篇已有正文 | **仅 flat**：S1、S2、Binoculars，已有可用者 |

Q/L/S 一次 Base＋Instruct 前向同时产生 F/A/W/L 四个解析统计量，并保存正式 Fast/LAPD 数值供六/九候选选择。不要把解析 L 与 10,000 次抽样 LAPD 混用同一列。无需把 raw、clean 再扩到全部跨族评分器、第二轮自然采样和三种新增检测器。下文 R0、raw、clean、flat 分别对应主执行单的 legacy_h1、source_raw、source_clean、flat_h1。

本轮是发现后的有界决策测试，不称为新的独立外部确认。natural-2 已经被 H1 分析使用，只是不同生成随机种子的复采一致性检查，仍复用同题及同一固定提示轮次，不是新的保留测试集。

## 1. 现有接口与不能直接复用的入口

### 1.1 H1 生成和评分缓存

数据目录由 BASE_DIR 下的 runs/P01h_A2 决定：

- H/private/SE_tasks.jsonl：qid、domain、natural、bridge 原始用户提示。
- H/H1/private/{run}/*.json：outputs 内有 answer、text、generated_ids、finish、framed、leak、trace、valid、w150 等。
- H/H1/private/scores/{Q,L,S}/{run}/*.jsonl：已完成逐题评分。
- H/private/SE-{domain}-{calibration,human_test}.jsonl：固定人写分组。
- H/report/external_manifest.csv 及 H1/report/protocol.json：来源和散列。

对应代码：

- code/p01h/h1_decode.py：outcome() 的 answer 已经剥离隐藏思考块；text 是剥精确回声后调用 clean() 的结果。strip_echo() 可复用。
- code/p01h/h1_score.py：Scorer.encode() 和 Scorer.score() 可复用；P0 正文评分无题目、无思考链，Base/Instruct 使用相同 token IDs，评分目标为正文 token 2 至末尾。
- code/p01h/moments.py：解析 F/A/W/L 的 num、sd、z。
- code/p01h/h1_analyze.py：load_scores() 的顺序为 lapd、fast、F、A、W、L。

**不要调用旧 Scorer.process()、h1.sh 或 h1_queue.sh 来运行新实验。** 它们会写 H1 原路径，旧 process 缓存只检查 qid/mode，无法区分表示；旧队列还包含生成与 W100 扩展。应在 code/p01i 新建薄适配器和独立调度器，只调用评分函数，输出到新 RID。

### 1.2 三种额外检测器

旧入口 code/p01/deploy.py 的 Detector.score() 对 S1/S2 返回 sigmoid 概率，不适合作为新主缓存。它的 corpus() 只读 RAID/HC3，也不能拿来装载 H1 数据。

- S1：可复用该文件的 Desklib 类和模型结构，新增原始 head logit 接口。
- S2：参考 code/p01d/m1_gpu_parity_s2.py 的原始 logit 前向与 batch parity 检查，不直接运行其绑定旧数据的 s2()。
- Binoculars：复用 ROOT/third_party/Binoculars 的已有官方实现及历史 Falcon 顺序，输出仍取负官方 score，使“高分更像 AI”一致。

## 2. CPU 冻结输入：不换题、不修生成失败

从六个已有 H1 run 的缓存读取，限定 source=SE。保留原有 valid/w150 判定及失败记录，不修改上限、不重新生成、不按“是否真正思考”删 ON 样本。

每个生成器冻结两个面板：

1. 四正文面板：natural-1 OFF/ON 与 bridge-1 OFF/ON 都合格；Smol 应复刻 1,910 题。
2. 六正文面板：再加 natural-2 OFF/ON；Smol 应复刻 1,857 题，供选择/评价及跨种子确认。Qwen 数量由冻结缓存计算，不臆填。

保存完整 qid 列表、题目顺序、domain、每个正文的来源文件 SHA、原资格状态。需要重建某个 raw 表示但无法完成时标记技术缺失；不得静默替换题目。统计时注明共同面板变化，不能把变小面板的差异直接当作纯表示效应。

## 3. 固定内容前缀：三个表示不能各自重新取 150 词

### 3.1 AI 原始正文

用 run 对应任务的 natural/bridge 用户提示，执行：

    raw_body, echo = strip_echo(record["answer"], user, "SE")
    legacy_full = clean(raw_body)[0]
    assert legacy_full == record["text"]

这里 raw 指**不剥 Markdown 的可见正文**，不是包含思考链的完整 generated_ids 解码。不得把 think、聊天角色 token 或原问题回声送入检测器，也不得发明新的宽松回声删除规则。

### 3.2 共同内容锚点

若分别执行 window(raw_body,150) 与 window(clean(raw_body),150)，Markdown 的独立标记可能占“词”，造成内容终点不同。应实现 clean_with_offsets(raw_body)，在保留 clean() 原操作顺序与输出的同时记录每个保留字符的原始下标。

clean() 的现有操作都是删除或保留子串：行首标题/列表标记、粗体标记、斜体匹配的外侧星号、过多换行及首尾空白。用相同正则匹配和切片传播索引；不要用模糊相似度或一次贪心字符匹配猜原文位置。

约定：

- legacy150 = window(legacy_full,150)，与历史 H1 AI 输入逐字相同。
- 从该窗口最后一个保留字符的映射取得 raw_end；可扩展至同一原始非空白词的末尾，保留该词的关闭格式符号，不纳入下一个正文词。
- raw150 = raw_body[:raw_end]。
- clean150 = legacy150。
- flat150 = " ".join(legacy150.split())。

**raw150 是同一 150 个清洗后正文词覆盖的原始片段，含其格式标记；不声称它恰好是 150 个原始空白词。** 三个表示共享正文内容终点。只对空白和格式表示作干预，不通过补后续词保持表面词数。

预处理产物记录原字符区间、词数、完整文本 SHA、窗口 SHA、删除比例、换行/段落/列表标记数和 token 数。原文、索引映射只留 school 私有目录。

## 4. 人写公平对照：先恢复同一答案，恢复失败不得删尾部

固定 SE 人写校准 5,037 篇、测试 3,021 篇，合计 8,058 篇，ID、角色和域不变。**H1 的 human 字段已经被 prepare.plain() 压平，不能把它重新命名为原始 raw。**

### 4.1 唯一恢复路径

只读现有 ROOT/data/p01h/stack-exchange-preferences 下、版本 c7bda74048748f55749cd663c3d8d1025a841fd9 的 parquet。按 site/qid/answer_id 精确找回同一篇答案；不下载新版本，不重选“更好”的答案。

在评分前冻结一个确定的 **HTML→Markdown** 可见正文转换器：实体按原规则还原，保留段落与换行，并将常见排版标签（`<h1>`–`<h6>` → `# `、`<strong>/<b>` → `**...**`、`<em>/<i>` → `*...*`、`<ul><li>` → `- `、`<ol><li>` → `1. `）映射为标准 Markdown，保留可见链接文字，不补 href、图片说明、引文或原文没有的内容，不把原始 HTML 标签直接输入检测器。将此转换结果作为人写 `source_raw`，再对其施加与 AI 相同的 `clean()` 得到人写 `source_clean`，从而保证人写与 AI 在 `source_raw`（均带 Markdown）和 `source_clean`（均去 Markdown、保留段落换行）上结构对称。转换代码、依赖版本、hash 及人机各格式标记命中率写入规范与 `preprocessing_audit.csv`；不按检测结果挑转换器。

先用旧 `prepare.plain(original_html)` 与缓存中同 ID 的完整 human 核对身份，再对恢复的 `source_raw` 施加 `clean_with_offsets()` 生成 `source_clean` 及其 150 词锚点，按位置映射得到固定内容终点的 `source_raw150`。不得语义重写或另选答案。R0 仍使用原 H1 人写表示，作为独立历史参照。

恢复人写结构后，raw/clean 的人写输入可能不同于 H1；它们的新阈值移动是协议变化，**不要求公平 raw/clean 面板的整体 TPR、source_clean 文本或窗口词边界等于 R0**。必须记录这些内容边界差异，不把新旧比较包装为纯 Markdown 因果分解。`flat_h1` 则始终直接由旧 H1 canonical W150 构造，要求与旧输入的词内容一致；它不是恢复原文后另做的 flat。AI source_clean150 应复刻旧 AI 窗口。

### 4.2 阻塞规则

分两级处理：

1. **来源身份门禁（零容忍）**：若任意固定人写记录缺源、重复对应或旧 `prepare.plain(original_html)` 与缓存 `human` 的身份核对失败，**整个 SE 的 raw/clean 人机对称面板标记 blocked**。
2. **W150 边界收缩容差**：因为旧 `prepare.plain()` 曾把行内 HTML 标签替换为空格且压平换行，恢复结构后再跑 `clean()` 可能导致少量恰好 150 词的边际样本缩至 148–149 词。统计 calibration 与 human_test 各自的收缩条数、占比及是否位于旧校准集 top-2% 尾部：若两角色收缩率均 `≤ 1.0%`，不阻塞 `source` 分支，使用合格人写集合运行并额外报告排除明细与共同人写子集敏感性；仅当任一角色收缩率 `> 1.0%` 时标记 blocked。任何情况下均不得把压平 human 换名为 raw 或借别的库补齐。

flat 主分析仍可继续：使用所有原 H1 人写 ID 的既定 150 词输入统一压平（并校验与旧 H1 人写逐字节一致，一致时直接复用 Q/L/S 缓存），对 AI 使用相同 clean＋空白规范，明确其人写来源是“原 H1 已清洗可见内容”。不得用这一结果声称恢复了原始人写布局。

无需另开“换数据、换转换器、扩大人工修补”的后备轮。技术阻塞进入最终局限性，不改本轮边界。

### 4.3 校准规则

每个 来源×表示×检测器 独立使用该表示的人写校准分布取 linear p99，严格 score > cutoff；一个阈值必须跨生成器、提示协议、OFF/ON、自然采样轮次共享。独立人写测试只报告 FPR，不能用于挑阈值。

同一表示不同算法拥有各自阈值。不得给 AI 条件分别校准，也不得沿用 RAID/HC3 阈值。报告实际 FP/分母、区间、分域 FPR、阈值处 ties 与分数唯一值个数。

## 5. 前向、缓存和数值身份

### 5.1 所有改变 token 序列的输入都重新完整前向

可复用 Scorer.encode()/score()；保持 P0、tokenizer 配对一致、BF16 模型前向及 FP32 log-softmax、FP64 聚合的现有口径。在 `code/p01i` 的新前向输出中，除既有 `moments`（`fast/align/weighted/lapd` 的 `num/sd/z`）外，顺带用已在显存中的同一 `b`、`u`、`p`、`labels` 张量计算并落盘 4 个未标准化诊断标量：`mean_u`、`mean_b`、`mean_u_minus_b`、`mean_H_base`（零额外前向成本，不修改 `code/p01h/moments.py`）。raw/flat 不能靠从旧 token 分数里删除换行、调权或重算均值得到，因为后续上下文和全词表矩都变了。

旧 AI clean 分数和与旧输入逐字节一致的人写 `flat_h1` 分数可在来源、窗口文本、模型、实现与种子 hash 对齐后直接复用（跳过重复 GPU 前向，并在运行记录注明 alias；对于复用缓存缺失 4 个新标量的条目，对应标量记为未重算，不影响主 TPR/FPR/选型计算）；新恢复的人写 raw/clean 需要重新评分。若不同表示产生完全相同输入与完整评分身份，可复用同一前向，记录 alias。

官方 LAPD 需要随机种子时使用原 H1 seed 规则及原 run/qid/mode，表示间共享该随机流；原规则不变有助于 legacy 复刻。解析 F/A/W/L 单列。模型在校准集与 AI 上必须用同一实现、dtype 和公式。

### 5.2 新缓存至少包含

- origin_run、qid、source、domain、mode、生成记录 SHA；
- representation、renderer/clean/window 规范 hash、raw span、完整文本及输入 token ID hash；
- model/tokenizer 权重和配置 hash、实现源码 hash、库版本、dtype；
- P0/上下文、特殊 token、padding/truncation 规则、输入上限；
- 抽样统计量的 seed 与 draws；解析统计量的 num/sd/z；
- total_token_length、actual_input_length、truncated、finite、状态与耗时。

主键不能只用 qid/mode。先冻结 manifest，再写新 RID 私有分片，atomic rename；断点续跑验证身份再命中。不得写回 H1、P01 或 P01d。简单改变缓存目录而不改变身份验证不够。

## 6. 新增检测器适配：仅已有权重，仅 flat

### 6.1 S1 Desklib

路径 ROOT/models/p01/ai-text-detector-v1.01。复用 deploy.Desklib 的 masked mean pooling 与单输出 classifier，保存 sigmoid 前的 FP32 raw logit；概率只作为附加列。加载时显式传 `local_files_only=True` 并断言 FP32 权重。保持 tokenizer、special tokens 和原 768 token 上限；在 200 条固定样本上做 `batch=1` vs 计划 batch 以及 `padding=True` vs `padding="max_length"` 数值一致核验（容差 `≤ 1e-3`；通过则允许动态 padding 加速，否则回退 `padding="max_length"`）。

校验输出 shape=[batch,1]，高分 AI 的语义来自固定模型卡/历史配置，不从本轮 AUROC 挑正负号。模型卡既往列出 RAID；SE 的训练暴露未知，不能自动称为干净未见过。

### 6.2 S2 DACTYL

路径 ROOT/models/p01/dactyl-modernbert-base-finetuned。以 AutoModelForSequenceClassification 的 logits 评分，FP32，使用本轮预先固定的 2,048 token 上限并核实模型配置支持。该上限是新适配配置，不把旧 512-token 缓存当作相同输入复用。

若固定 checkpoint 为单 logit，取该列；若实际 head/config 与历史不符，停止该检测器并报告，不用 flatten() 混合两个标签。只有明确核实双分类标签时，才能使用预先记录的 AI−human logit margin。

不能从已饱和的概率通过 clip＋logit “恢复”信息，不能换 sigmoid 为别的激活函数。原始 head logit 是主分数；FP32/FP64 sigmoid 可附带诊断。记录校准和测试唯一值、ties、极值。

### 6.3 Binoculars

路径 ROOT/models/p01/falcon-7b 与 falcon-7b-instruct，源码 ROOT/third_party/Binoculars。保留旧 deploy.Detector("D3") 的官方模型顺序和参数，使用连续 compute_score，取负统一方向；不用官方固定 predict 阈值替代独立人写校准。

核对已有官方 tokenizer/BOS/padding、max_token_observed=512 等实际默认，完整写入身份。若实现使用双卡，必须同时持有两张物理卡的任务锁，不与单卡任务并发抢显存。

### 6.4 权重、截断与有限故障处理

所有 from_pretrained 使用本地路径和 local_files_only=True，并启用 HF_HUB_OFFLINE、TRANSFORMERS_OFFLINE。任一必需权重、许可、官方源码、tokenizer 或运行环境缺失时，该检测器标 blocked，不下载受限权重、不代换检查点、不增加 mdok 等后备模型。

按真实 tokenizer 记录超过输入上限的情况，不能隐藏 truncation。新增检测器主表可报告其固定官方容量下的部署表现，并明确“提交 W150，模型上限 N”；同时用已有评分生成无截断共同题的 CPU 敏感性表。不得把截断后的结果称作完整 150 词评分，不补生成、不临时升级上限。

只做小批固定样本的 batch=1 与计划 batch 数值检查，S1/S2 原始 logit 应保持与历史实现可解释的一致性；S2 可沿用历史 1e-3 的 batch parity 容差。OOM 只减少 batch/chunk；不改变 dtype、模型、正文或窗口。仍失败则留存阻塞证据，本轮不拓展新的替代方案。

## 7. 统计工作量与调度边界

完整 5,000 次共享重抽仅用于主 1% FPR 下的主要同题表示/提示对比与检测器选择。校准重抽 refit 阈值，题目索引跨表示、模式和检测器共享；选择/评价同题不跨折。其他 0.5/2/5% 预算用预定 fixed-cut 简表，不重复每种表示的全部 101 划分。

CPU 输入/资源审计与各可用检测器清单可以并行。GPU 前向按物理卡锁排队；Q/L/S 单卡 staging 时还需考虑 CPU RAM，不能照抄旧 160 文本缓存块导致多个 worker 同时囤积大词表张量。按固定小块运行，输出 batch/chunk 变化。Binoculars 若需双卡则独占。

不得通过调用旧队列间接启动生成。调度器仅允许 prepare、core_score、classifier_score、binoculars_score、stats、report 等白名单阶段；导出 actual_generation_count=0。

## 8. 验收与交付

有意义的验收仅包括：R0 已知数值复刻；去思考/回声及三表示内容锚点正确；人写全 ID 与来源一致；输入身份不混缓存；少量官方数值锚点；原始 logit 与截断记录；新增生成恒为 0。无需扩写大量只镜像实现的单元测试。

最终报告必须分别列出：

1. R0、三表示公平面板及阻塞状态，不能混成一张“新版主表”。
2. 每条件覆盖率、失败/截断/思考实际类型、格式改变比例。
3. 原始交互、flat 交互及同题直接变化；实际 FPR 与绝对 TPR。
4. 原六候选、加入 A 的候选、加入可用 S1/S2/Binoculars 的候选下，冻结选择规则的结果；fixed＋ON 对照保留。
5. natural-2 的 flat 复采一致性、不可外推的模型/来源边界。
6. 完成、blocked、未运行三类状态，实际 GPU 成本与新生成 0 次。

原文、隐藏链、人写源内容和逐 token 大文件只留 school 的新 RID 私有目录。仅小表、方法规范、代码及散列回传 Mac，不改历史门禁或 docs 决策。若当前证据未通过有限判据，输出未通过及原因，不自动发起下一轮扩库、扩模型或方法训练。
