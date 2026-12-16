# P01i 最小 CPU 阶段：候选检测器集合敏感性复核

这是 `P01i_execution_v1.md` 的 I1 统计实现附录。本阶段仅重算已经完成的 H1 缓存，不新生成、不重新前向；应在 school 用原私有缓存执行。I2/I3 的 GPU 重评分范围由主执行单规定，不能将本附录的 CPU 限制扩大到整轮。本设计依据公开快照 `fb77bd368338eaecf508042bed03b5119e27bc72` 的 `code/p01h/h1_prompt_check.py`、`h1_analyze.py`、`moments.py` 和 `posthoc_choice.csv`。范围或调度冲突时以主执行单为准。

## 1. 只回答这一个问题

原有六个正式检测组合产生的选型差距，在加入已经计算过的三个标准化未加权对齐基线 `A_Q/A_L/A_S` 后是否仍存在？

这次应完整比较“候选集合 × 四种选择依据”，而不是只给自然 OFF 选择规则增加 A，也不是拿全体题目上的最佳 A 与旧赢家直接比较。全数据赢家会重新引入评价集选型，且会漏掉最关键的可能性：加入 A 后，固定 OFF 规则本身就可能选到稳定检测器。

所有新结果仍标为**事后候选集合敏感性分析**。它不构成新来源复验，不将 A 宣称为新发明，也不证明隐藏思考、共模抵消或自信息加权的因果机制。

## 2. 冻结范围

| 项目 | 固定设置 |
|---|---|
| 数据来源 | 只做原有选型实验的 Stack Exchange；arXiv 不补做选型主表 |
| 生成器 | Qwen 和 Smol 分别做，不混合成一个新平均数 |
| 输入窗口 | 原 H1 W150，沿用原清洗与合格记录；原文/清洗诊断由执行包的另一阶段处理 |
| 三个生成批次顺序 | `natural-1`, `natural-2`, `bridge-1` |
| 模式顺序 | `OFF`, `ON100` |
| 主工作点 | 目标 FPR 1%，`np.quantile(..., .99, method='linear')`，严格 `score > cutoff` |
| 阈值来源 | 原来源的人写 calibration；同一检测器跨模式、批次、折和候选集合共用阈值 |
| 主分割 | 原 `split()`，域内随机分两折；沿用 `[20261214, gi, 99]`，Q 的 `gi=0`，S 的 `gi=1` |
| 评价文本 | 每折均只用另一折题目的 `natural-2`；同时报 OFF、ON |
| 主不确定性诊断 | 5,000 次重抽，批次 64，原配对与校准重抽规则不变 |
| 分割/预算敏感性 | 原 101 种分割和 `.005/.01/.02/.05`，仅固定经验阈值，不为每个预算另跑 5,000 次 |
| 选择依据 | 必须同时保留 `fixed_OFF`, `fixed_ON`, `natural1_OFF`, `natural1_ON` 四行 |

主关注量预先写成：**Smol 在 1% 目标 FPR 下，`natural1_OFF` 相对 `fixed_OFF` 的 natural-2 ON 检出差，在六候选与九候选之间改变多少。** Qwen 是预定边界检查；另外两种选择依据是必要控制，不能事后省略不支持叙事的行。

## 3. 候选集合与字段，必须按名字提取

历史 `ALGS = ('lapd','fast','F','A','W','L')`，按 Q、L、S 评分模型对展开。原始记录中的 A 字段是 `record['moments']['align']['z']`，经 `load_scores()` 展开后名字为 `A_Q/A_L/A_S`。

```python
OLD6 = ('lapd_Q', 'fast_Q', 'lapd_L', 'fast_L', 'lapd_S', 'fast_S')
ADD3 = ('A_Q', 'A_L', 'A_S')
ALL9 = OLD6 + ADD3
POOLS = {'published6': OLD6, 'published6_plus_A3': ALL9}
RULES = ('fixed_OFF', 'fixed_ON', 'natural1_OFF', 'natural1_ON')
```

小写 `lapd` 保留原版 10,000 次 Monte Carlo 评分；不得用大写解析 `L` 替换它。A 使用原有解析标准化得分，不得改成原始 `u-b`、另加符号变换、重新调参或换激活函数。也不要把 `F/W/L` 顺手加进候选池；本次只检验明确的三个已有基线。

## 4. 数据口径与覆盖门禁

使用 `h1_analyze.load_scores(run, 'QLS')` 的只读逻辑读取人写及六个生成批次。构造 `x9[question, run, mode, candidate]`，其中 run=3、mode=2、candidate=9。

同一生成器内，要求三批 × 两模式的六篇输出全部合格，且九个分数均有限。**六候选与九候选必须在完全相同的题目、相同顺序上比较。** Qwen 和 Smol 各自维持原样本，不强行取两生成器交集。

对当前冻结缓存，应复现：

- Qwen：1,971 道共同合格 SE 题。
- Smol：1,857 道共同合格 SE 题。

先分别计算旧六候选的 `keep6` 与九候选的 `keep9`，断言二者相同；同时确认 A 的 human calibration/human_test 行完整且有限。原 scoring JSON 声明完成并不代替这个逐键检查。

若 A 缺字段、出现非有限值、或两池覆盖集合不同，输出问题记录后停止本 CPU 阶段。不能悄悄删题以制造可比性，不能把新增缺失填成零，也不能因此启动模型补评分。缺失修复是否需要已有缓存以外的计算，由外层执行包单列处理。

题目排序、calibration 顺序与历史脚本一致。导出样本、校准和测试集合的条数、域计数及有序键散列；逐题键和 fold 映射仅保留在私有运行目录。

## 5. 建议的代码组织：新增脚本，不改历史结果

新增 `code/p01i/cpu_choice_pool.py`。从 `p01h` 复用只读数据加载和 `split()/idx()`；不要直接修改 `h1_prompt_check.py` 的全局 `DETS/COLS` 后反复调用，也不要调用历史 `main()`，以免覆盖 `posthoc_*.csv`。

建议新增以下函数：

1. `load_choice_inputs(source_h, gen)`：返回九候选分数、题目键/域、cal/test 分数和域标签，执行上述覆盖检查。
2. `refit_cuts9(cal9, cal_domains, reps=5000)`：沿用原 `[20261214, si]` 校准 RNG；SE 的 `si=0`。一次重抽产生九列阈值，前六列用于原池。每个重复的九候选共享同一批人写索引。
3. `choice_draws_two_pools(x9, domains, cuts9, gi)`：一次生成主 fold 和题目重抽索引，两个候选池共享；返回原始数组，不只返回摘要字典。
4. `held_fpr_draws(h9, held_domains, cuts9)`：人写测试只用于评价，使用单独固定 RNG，不能改变旧校准或题目 RNG 的取数顺序。
5. `summarize_pool_results(...)`：产生绝对率、四规则、候选池直接差和原池复刻记录。
6. `split_check_two_pools(...)`：在原 101 次 fold 序列、四个预算上，对两个池和全部四规则一起计算。

入口可采用 `--source-h <既有H根目录> --out <新RID输出目录>`；若复用 `h1` 的环境变量解析，应在导入这些模块前明确设置 `H` 指向**既有 H1 来源**，将新输出目录作为独立参数传递，不借用 `h1.REPORT` 写结果。

## 6. 选择/评价核心实现

保持原 `decision()` 的语义。推荐只把它改成一个新增的、显式接收候选集合的局部版本，并返回数组：

```python
# y: [5001, pool=2, rule=4, eval_mode=2]
# w: [5001, pool=2, rule=4, all_candidate=9]
# folds are created ONCE per generator with the original RNG.
fold = split(domains, rng)
strata = [f'{d}/{f}' for d, f in zip(domains, fold)]
sizes = np.bincount(fold)

for cut_batch in cuts9_batches:
    # The same ii/cuts/hits are reused by every pool and rule.
    ii = idx(strata, len(cut_batch), rng, is_first_batch)
    hits9 = x9[ii] > cut_batch[:, None, None, None, :]
    for test_fold in (0, 1):
        held = fold[ii] == test_fold
        train_rate9 = (hits9 * (~held)[:, :, None, None, None]).sum(1) / sizes[1-test_fold]
        # fixed OFF, fixed ON, natural1 OFF, natural1 ON
        train9 = np.concatenate([train_rate9[:, 2], train_rate9[:, 0]], axis=1)
        # Evaluate natural2 only; evaluation outcomes never enter train9.
        held_total9 = (hits9[:, :, 1] * held[:, :, None, None]).sum(1)
        for pi, pool_name in enumerate(POOLS):
            train = train9[:, :, pool_indices[pool_name]]
            best = train == train.max(axis=2, keepdims=True)
            local_w = best / best.sum(axis=2, keepdims=True)
            w9 = scatter_to_nine_columns(local_w, pool_indices[pool_name])
            y_batch[:, pi] += w9 @ held_total9.transpose(0, 2, 1) / len(x9)
            w_batch[:, pi] += w9 * sizes[test_fold] / len(x9)
```

保留原 `decision()` 的精确相等并列规则；每个 bootstrap 重复都要用该次重新校准阈值和重抽后的训练半重新选择。**不能固定全数据赢家、不能仅对评价半重抽、不能对两池分别用不同 RNG 重抽。**

同题所有协议/模式/采样始终在同一折。每个域×fold 分层有固定人数，抽中重复题仍只属于原来的 fold，不把它的另一个副本放到训练外。

保存原 ID→fold 映射供整轮共用。I1 的九候选应维持原完整共同集合；I2/I3 若技术缺失导致共同集合缩小，按 ID 继承原 fold，并重新计算剩余折规模，不能对较短数组重新调用相同 seed 的 split 后声称分折相同。候选池/表示间直接差始终按 ID 取共同集合和共享索引。

并列权重表示在并列赢家之间均匀随机选择时的期望性能，与原代码一致；不是九检测器平均分数的 ensemble，也不是 OR 告警。评价使用两折样本数权重，不因两折稍有不等而改成不加权的二分之一。

## 7. 锁定需报告的量

记 `Y[p,r,m]` 为候选池 p、选择规则 r，在自然第二轮评价模式 m 上的折外检出率。所有量在同一次重抽中直接相减。

### 7.1 绝对表现：两生成器 × 两池 × 四规则，全部保留

- `Y_OFF`、`Y_ON`、`Y_ON - Y_OFF`。
- 每折所选候选的完整权重、合并权重；bootstrap 中各候选的平均选择权重。
- 所选规则的独立人写实际 FPR。

### 7.2 每池内部，按规则相对 fixed_OFF 的差

```text
gap_OFF[p,r] = Y[p,r,OFF] - Y[p,fixed_OFF,OFF]
gap_ON[p,r]  = Y[p,r,ON]  - Y[p,fixed_OFF,ON]
thinking_increment[p,r] = gap_ON[p,r] - gap_OFF[p,r]
```

四行都导出，fixed_OFF 的相对差为零。`thinking_increment` 必须保留：它帮助区分“选型普遍改善”与“开启思考后额外出现的后果”。不得因为 ON 差较大就省略 OFF。

### 7.3 两池之间，同规则直接差

```text
pool_uplift[r,m] = Y[pool9,r,m] - Y[pool6,r,m]
gap_change[r,m]  = gap_m[pool9,r] - gap_m[pool6,r]
increment_change[r] = thinking_increment[pool9,r] - thinking_increment[pool6,r]
```

主关注 Smol、alpha=.01、r=natural1_OFF 的 `gap_change[...,ON]`，但**同时展示 fixed_OFF 自身的 `pool_uplift`**。如果旧差距消失，最可能有价值的解释是候选集合改变了 fixed_OFF 的选择，而不是“自然条件选择者又获得了一个更强方法”。

不要算 `max(natural2_ON) - selected` 作为主“遗憾”：这个 max 会读取整个评价集来确定赢家。这里是预定选择规则之间的实测差，不等于相对未知真实最优检测器的严格 regret。

## 8. 不确定性与 FPR

### 8.1 旧结果重抽协议保持原样

主结果维持 5,000 次域内校准重抽 + 域×fold 题目重抽，两个池共享。第 0 行是原始点估计，摘要取后 5,000 行的 2.5%/97.5% 分位数。可以另报全九候选的 bootstrap 选择频率，不能只保留旧 `boot_fast_S` 一个字段。

由于包含离散 argmax 和近并列，这些分位数标为**bootstrap 稳定性区间/诊断**，不包装成新确认性假设的严格置信覆盖保证。既有 H1 已被反复查看，本次所有新增量也不是预注册发现检验。不要追加未经计划的显著性挑选或“六/九格校正后因此证明机制”的说法。

### 8.2 实际人写 FPR，计算与选择隔离

对每个候选按其 calibration 阈值计算 held-human 的 `FP/N`。不可借用 human_test 重新调 cutoff，也不可先看实际 FPR 后把不利候选从九池剔除。

选择策略有两个折的赢家/并列权重，其 FPR 点估计是这些权重下的 held-human FPR 加权平均。不要将可能为小数的“期望误报数”当成一个整数二项分子套区间。

若报告策略 FPR 的稳定性区间，可额外按人写域分层重抽 held-human，使用与校准及题目 RNG 完全分开的固定种子；同一人写重抽用于所有池/规则/生成器，与同次 `cuts9[b]` 对齐。这样既报告阈值与人写样本波动，又不改变旧六候选结果的随机序列。

九候选中 A 的实际 FPR 也要显示。原有实际 FPR 不相同并不自动否定比较，但结论只能说“共同目标预算下各自校准”，不能写成所有候选都精确处于 1%。

## 9. 101 种分割敏感性必须扩展四行，不只原 natural1_OFF

沿用旧 `split_check()` 的 seed 规则：`[20261214, gi, 99] + ([seed] if seed else [])`，`seed=0..100`；每个 alpha 使用同一组 folds，经验 calibration 阈值固定。

对每个生成器、alpha、split，先算全部四规则在两个池的 natural2 OFF/ON，然后计算第 7 节的池内差和池间差。两池和所有规则共享分割。

摘要至少含 `original/minimum/median/maximum`、四规则的胜者/权重，以及主 `gap_ON` 和 `gap_change_ON`。**101 次只是重复使用同一批题的敏感性，不是 101 个独立实验；不得以“101次显著/成功”计数当统计检验。**

## 10. 复刻门禁与最少必要检验

只做与本改动直接相关的检查，不扩展无关测试：

1. 九池旧六列的 score、cutoff、人写 FP 和样本键与旧六池相同；在函数层断言。
2. 同池每个 rule 的权重和为 1；旧池新增三列权重全为 0；每折训练/评价题键无交集。
3. 原六池的新点估计、5,000 次摘要及原始选择权重应复刻 `posthoc_choice.csv` 的全部 24 行（不是只比 38.93 那一行）；容差 `1e-12`。如 BLAS/NumPy版本造成更大差异，先解释和保留差异，不自动放宽到实质百分点误差。
4. 原六池的四预算原有 natural1_OFF 101split 摘要应复刻 `posthoc_splits.csv` 的 8 行。
5. 一个小型合成例核对：并列赢家、域内两折不等人数、共同题重抽后索引按分层重排。另设一个原最佳候选唯一的例子：新增列复制这个候选在全部训练、评价和人写上的分数，此时应只产生相同候选之间的权重重分配而不改变期望检出率。不要把该性质扩大到原来已与其他不同候选并列的情形——重复一列会改变并列集合的权重。这个检查验证新增参数化，不重新测试整套项目。

当前原六池应有以下点估计锚点：

| 生成器 | 规则 | natural2 OFF | natural2 ON | ON 相对 fixed_OFF |
|---|---|---:|---:|---:|
| Qwen，n=1971 | 四规则均选 LAPD-L | .8741755454084221 | .9573820395738204 | 0 |
| Smol，n=1857 | fixed_OFF，Fast-S | .9063004846526656 | .5648896068928380 | 0 |
| Smol，n=1857 | 另外三规则，LAPD-L | .9402261712439418 | .9542272482498654 | .3893376413570274 |

这些是复刻检查，绝不是九池要达到的目标。

## 11. 最小有决策意义的交付物

建议只输出以下四个公开小文件和一份短解释；逐题 fold、重抽缓存留在 school 的新私有 RID。

1. `choice_pool.csv`：2生成器×2候选池×4规则的绝对OFF/ON、变化、独立FPR、原始选择权重与 bootstrap 选择权重；保留原量纲比例和显示用pp，不混用。
2. `choice_pool_contrasts.csv`：第7节各直接配对差及稳定性分位数，注明探索性。必须含四规则，不只主关注那一行。
3. `choice_pool_split_sensitivity.csv`：四预算×两池×四规则的101分割摘要及两池差摘要；原始每split数值可在私有目录保存。
4. `choice_pool_audit.json`：源代码/输入散列、候选名单、alpha、精确种子、样本/人写人数、域计数、fold规模、覆盖检查、24行及8行历史复刻最大误差、每候选原始cutoff与held FP/N、输出散列。
5. `choice_pool_readout.md`：一张16行选择规则表，加一张Smol/Qwen两池差表；明确回答“加入已算好的 A 后，固定OFF选型是否也改善、原选型差距还剩多少”，不扩写新因果机制。

## 12. 分支与停止边界

这是一个一次性的候选集合检查。**无论结果好坏，计算完上述固定输出即结束本 CPU 阶段；不自动增加生成器、数据集、候选列或阈值网格。**

- **输入/复刻失败：**停止本阶段，报告缺失、mask差异、历史偏差的具体记录；不得继续出新的科学判定。
- **九池四规则在两折选择相同赢家/并列权重，主工作点的差为零：**结论是“在该候选集合中，原规则差距消失”；同时说明101分割和校准重抽是否稳定。不能继续用原38.93pp作为对充分候选集合仍适用的选型风险证据，也不能把A称为由本实验发明的新修复方法。
- **点估计差消失，但分割或重新校准时差距波动很大：**结论是“候选池与选择不稳定性共同影响观察”，不能把单个零点说成普遍消除，也不能挑回一个分割恢复旧故事。
- **九池仍保留正差或部分缩小：**报告真实剩余幅度、四规则与预算边界；它说明旧差距不完全由漏掉A解释，但仍不把同批数据的这次重算称为独立复验。是否有论文价值由整个证据链评估，不再在本CPU阶段移动判据。
- **两生成器结果不同：**分别保留，不用一个新平均数掩盖边界。

本阶段不另立任意“5/10/15个百分点顶会门槛”。最有决策意义的是补齐候选后选择器本身怎么变、差距保留多少、是否只在某工作点/分割存在。I1 科学结果无论正负，继续完成主执行单已规定的 I2/I3；仅技术阻塞影响依赖它的组件。本脚本不能根据结果自发扩实验。
