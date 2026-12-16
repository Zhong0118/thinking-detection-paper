# P01i 运行记录

**I0–I4 已完成，全部六组评分可用。** RID 为 `I_20261215T102624Z`。P01i 新增生成 0，未增加训练、来源、权重或工作点。全部推断为 H1 之后的诊断。四个附带诊断标量的可用范围受旧缓存限制。时间均为 UTC+8。

## 冻结与验证

- Mac 与参考 HEAD 同为 `fb77bd368338eaecf508042bed03b5119e27bc72`。启动时受版本控制的文件无差异，只有执行包内 6 个文件未跟踪。包内旧 SHA256SUMS 与 P01i_README.md、P01i_codex_prompt.md、P01i_execution_v1.md、P01i_implementation_notes.md 不一致。未覆盖执行包，按实际文件冻结，详见 inputs.json 的 mac 字段。P01i 的评分计划、样本散列、原始实现版本分别记录在 protocol.json、plans.json、samples.json、implementation.json。导出修正另见 export_audit.json。
- I0 核对了 H1 来源、分数、模型和代码标识，SE 原人写身份 8,058/8,058 均匹配。保留 23,889 篇合格 AI 现有回答。登记人写加 AI 共 31,947 篇，额外三个检测器每个均完成相同的 31,947 篇。历史 arXiv 与 W100 只读缓存。
- I1 用原域内两折，Qwen 两折为 984/987，Smol 为 927/930。旧六池 24 行复刻最大误差为 0，8 行分割摘要为 1.39×10⁻¹⁶。校准、独立人写和题目分别重抽，各池共享抽样。选择折与评价折按题隔离。并列最高均分，按评价折题数合并。CPU 合成对照覆盖并列、不等折、同题重抽重排、重复候选、原文偏移边界及解析矩一致性。
- I2 采用 BF16 模型、FP32 对数概率、FP64 聚合，沿用 H1 的 P0 模板和原种子。正式 LAPD 用 10,000 次采样。Q、L、S 各 4 篇历史锚点的最大绝对误差为 0，容差 0.001。Fast、LAPD 和解析 F/A/W/L 共享前向。
- I3 仅使用已缓存权重。S1 为 Desklib v1.01，S2 为 DACTYL ModernBERT，均保存单维 AI 原始 FP32 logit。200 篇单条与动态批次最大绝对差分别为 7.63×10⁻⁶、7.53×10⁻⁵，S1 动态与固定填充最大差 5.42×10⁻⁶。D3 为 Binoculars，单卡顺次运行 Falcon 双模型，采用官方连续比值的负数。抽查 4 个分词锚点一致。
- I4 对全部指定评分组完成联合统计。旧六池、九池做 101 个固定阈值分割检查。1% 主对照使用 5,000 次直接配对重抽，次级仅 0.5%、2%、5%。最终结果与去留建议见 decision_readout.md。

## 运行与费用

从 2026-12-15 18:26:24 首次核查至 12 月 16 日 16:53:13 首次完成统计和报告，墙钟共 22.45 小时，含排队。I4 统计约 108 秒。按调度器启动至回收进程的时间累加 **12.853 GPU 卡时**，包含加载、校验、失败尝试和回收检查间隔。成功保存的分片内计时合计 12.691 小时。没有计入 RP1、自主排队或事后人工复核的 GPU 开销。GPU 0 和 1 的物理 UUID 分别为 `GPU-9348be96-dd8e-0244-73d5-81613d7622bd`、`GPU-a4035aa7-b1e1-cd6c-f6a7-a89f1c8ec806`。

| 评分组 | 唯一完成文档任务 | 复用 H1 | 复用本轮相同输入 | 进程卡时（小时） | 成功进程峰值（GiB） |
|---|---:|---:|---:|---:|---:|
| Qwen | 38,000 | 21,928 | 4,169 | 4.279 | 19.11 |
| Llama | 41,940 | 33,876 | 4,169 | 3.969 | 18.18 |
| Smol | 37,909 | 21,851 | 4,169 | 1.663 | 9.05 |
| Desklib | 31,947 | 0 | 0 | 0.067 | 5.85 |
| DACTYL | 31,947 | 0 | 0 | 0.025 | 0.89 |
| Binoculars | 31,947 | 0 | 0 | 2.850 | 14.69 |
| 合计 | **213,690** | **77,655** | **12,507** | **12.853** | — |

文档任务按评分组和输入去重，双模型组每项需要两个模型前向。锚点、失败批次和重试的重复计算不计入唯一完成数。Qwen 最终进程复用了本轮早先写入的 8,704 项，新增 29,296 项，合计 38,000。这 8,704 项不重复计入复用列。更细的 token、缓存和计时见 token_audit.csv、cache_plan.csv、gpu_cost.csv 和 implementation.json。

## 完整性与限制

- 统一空白后人写 W150 有 8,054/8,058 篇逐字节相同，校准 3 篇、测试 1 篇需新评分，词序列全部相同。对称结构分支人写校准缩短 8/5,037（0.159%），测试缩短 3/3,021（0.099%），各自在门限内。共同人写面板为 5,029/3,018。排除项与旧校准前 2% 的交集见 excluded_tail.csv。
- AI 对称原文采用完整清洗的字符偏移取窗，15,972 篇的清洗结果逐字节复现 H1 窗口。人写恢复结构后，校准 497 篇、测试 329 篇的清洗词序列与旧版有差别。跨边界清洗可能改变前缀，记录人写 39 篇、AI 144 篇，均按整篇原始偏移锚定。preprocessing_audit.csv 的 boundary 和 content_changed 是源文档级标记，按表示重复列出，不能跨表示求和。
- S1、S2、D3 上限分别为 768、2,048、512 tokens。唯一截断为 D3 的一篇人写校准样本（633 → 512）。排除此文并重新校准，三种新增检测器在主工作点的各批配对 OFF、ON 检出率及测试误报率点估计均未变。所有生成器的短答、无效和拒答标签按原记录保留，类别可以重叠。coverage.csv 的合格率与 detector_rates.csv 的各批配对率、representation_effects.csv 的四篇和六篇共同题面板应分开读取。
- 仅随新前向记录 mean_u、mean_b、mean_u_minus_b 和 mean_H_base。旧 H1 标量无法还原它们。自然首轮统一空白下，Smol 1,923 对、Qwen 1,984 对均有四项数据。带标记原文为 1,673/1,923 和 1,978/1,984。固定提示带标记原文仅 6/1,992 和 8/2,015。AI 的 source_clean 全部命中 H1，因此该表示四项标量的配对数为 0。缺失集中在输入未变的文本，不能当零或当随机缺失。未为这些附记重做模型前向。同篇 raw−clean 的正式连续分数差使用全体相应合格文档，不受附记缺失影响。详见 raw_moments_summary.csv 的 eligible 和 n。
- H1 复用中间值仅用于授权的事后评估。所有私有文本、逐题分数、分片、重抽数组均留在 school。

## 失败、恢复与交接

1. 首次准备时内部字典 Fast 与 LAPD 的列顺序和旧实现相反，按历史 ALGS 取列后完成复核。调度模块最初与 Python queue 同名，重命名 gpu_queue 后通过。两者均在新评分前解决。
2. Llama 在 GPU 1 完成。12 月 16 日 00:28 的 Qwen 首次启动在校验时显存不足。原队列继续在当时空闲的 GPU 0 依次完成 Smol 和三个补充检测器。初次 postqueue 因 Q 尚未完成而退出，未提前汇总。07:00 的 Qwen 补跑后来与同卡进程共用显存，在包含 618 token 输入的分片中降至单篇仍显存不足，08:09 退出。136 个分片共 8,704 项完整保留。未删掉长输入或更改计算精度。
3. 用户要求 GPU 0 留给同学后，11:43 起用 P01i 项目内锁排除该卡直到调度器退出。13:43:56 按授权保存 RP1 断点并暂停其 GPU 生成进程，exit=3 属主动暂停。13:44:23 仅在 GPU 1 续跑 Qwen，16:51:24 完成。队列最终 failures 为空。16:53:13 记录 I4_stats_ok，S1、S2、D3 全部可用。
4. 16:53:27 school 验证初版汇总 SHA-256，16:53:28 RP1 继续原 test qwen 队列。18:49 复核时，暂停前第 9 片 494 条记录的前缀哈希完全一致，该片续写 27 条，最新日志为第 11 片。GPU 1 正在运行原任务，未重复启动。RP1 与 P01i 生成计数完全分开。
5. 原定 17:40 本机检查因执行组件缺失未能连接。恢复后核实初版 35 份小汇总两端散列一致。复核发现选择表 boot_weights 的平均误含第 0 行原始点估计。已在 Mac 的 choice_pool.py 将平均范围改为 w[1:,pi,ri]，单向同步，并用原 4 份 decision.npz 在 CPU 重导两份选择表，未重抽或重选。最大权重修正 0.00587 个百分点，两个表其余 1,480 个字段值逐一相同。全部权重与 5,000 次重抽均值逐项吻合。原协议及初版 choice_pool_audit.json、implementation.json 仍记录冻结时散列。school 的 private/pre_export_fix 保留初版选择表、清单及脚本。修正后代码和输出散列对应 export_audit.json，最终发布校验以 SHA256SUMS 为准。

## 代码与实际命令

Mac 的 code/p01i 下，inventory.py 负责输入与模型盘点，prepare_views.py 和 text_views.py 负责身份核对、渲染、偏移锚点与样本冻结，plan_scores.py 固定分词和缓存键，choice_pool.py 完成两折选择与直接差，score.py 负责所有评分组，gpu_queue.py 和 run.sh 负责离线环境与物理卡互斥。diagnose.py 汇总表示与检测统计，finalize.py 生成初版报告并封存，check_i.py 执行针对性检查，base_i.py 限定路径和读写。最终两份说明由核实底表后人工补全，再以 finalize seal 重建清单。普通 finalize 会重新生成初版说明。

以下为已执行阶段的记录。原始调度在 GPU 0 禁用前已启动，之后独立持有 GPU 0 的项目内锁。当前任务已结束，无需重启。只允许在 GPU 1 空闲时使用该卡。

```bash
# Mac
git rev-parse HEAD
git status --short
git diff fb77bd368338eaecf508042bed03b5119e27bc72 -- code
rsync -a code/p01i/ school:projects/thinking-detection-paper/code/p01i/

# school
cd ~/projects/thinking-detection-paper/code/p01i
rid=I_20261215T102624Z
bash run.sh "$rid" inventory
bash run.sh "$rid" prepare_views
bash run.sh "$rid" plan_scores
bash run.sh "$rid" choice_pool
bash run.sh "$rid" check_i
bash run.sh "$rid" diagnose history
# 历史调度入口为 gpu_queue。以下为排除 GPU 0 后等价的单卡入口，仅作记录。
# flock -n -F /data/zhongxu/thinking-detection-paper/runs/P01i_decision_v1/GPU-9348be96-dd8e-0244-73d5-81613d7622bd.lock bash run.sh "$rid" gpu_queue
bash run.sh "$rid" finalize snapshot
bash run.sh "$rid" diagnose
bash run.sh "$rid" finalize
# 仅在补全报告后执行
bash run.sh "$rid" finalize seal

# Mac
d=runs/P01i_decision_v1/I_20261215T102624Z
rsync -a --include='*.json' --include='*.csv' --include='*.md' --include='SHA256SUMS' --exclude='*' school:/data/zhongxu/thinking-detection-paper/"$d"/report/ "$d"/
(cd "$d" && shasum -a 256 -c SHA256SUMS)
```

没有修改 docs、历史实验或 H1 主检验，未提交或推送 Git。
