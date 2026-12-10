"""Render the section-6 card from validated counts and seeded source examples."""
import csv
import re

from fetch_data import RELEASES


def totals_table(rows):
    header = ["| 源划分 | 语言 | 文档 | 纯人写 | 纯 AI | 混合 | 未判定 | 异常行 | 有效 AI 区间 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        counts = [f"{r[k]:,} ({r[k+'_fraction']:.1%})" for k in ("human", "ai", "mixed", "unknown")]
        header.append("| " + " | ".join([r["split"], r["language"], f"{r['documents']:,}", *counts,
                                         f"{r['invalid_rows']:,}", f"{r['ai_spans_total']:,}"]) + " |")
    return "\n".join(header)


def distribution_table(rows):
    lines = ["| 源划分 / 语言 | 正文字符 | 正文词 | 区间数/篇 | 混合篇 AI 字符占比 | 区间字符 | 区间词 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        values = []
        for metric in ("document_chars", "document_words", "ai_spans_per_doc", "mixed_ai_char_fraction",
                       "ai_span_chars", "ai_span_words"):
            f = ".1%" if metric.endswith("fraction") else ",.1f"
            values.append(" / ".join(format(r[f"{metric}_{q}"], f) for q in ("p50", "p95"))
                          if r[f"{metric}_n"] else "—")
        lines.append("| " + " | ".join([r["split"] + " / " + r["language"], *values]) + " |")
    return "\n".join(lines)


def topic_table(overlaps):
    lines = ["| 范围 | 划分对 | 共享非空 topic_id 数 | 左侧行数 | 右侧行数 |", "|---|---|---:|---:|---:|"]
    for r in overlaps:
        lines.append(f"| {r['scope']} | {r['left']} / {r['right']} | {r['shared_topics']:,} | "
                     f"{r['left_rows']:,} | {r['right_rows']:,} |")
    return "\n".join(lines)


def write_card(report, summary, audits, membership, n_ratios, decisions, overlaps):
    from prepare_data import tagged
    with (report/"stats/files.csv").open(encoding="utf-8") as f:
        files = list(csv.DictReader(f))
    buf = ["# 公开基准数据卡", "",
           "核验于 2026-12-08，school。坐标使用原串 Unicode 码点，区间左闭右开。"
           "统计保留原始空白和标点，词数按空白切分。OpAI 和 DAMASHA 的文档类别按有来源的非空白正文判断，"
           "字符占比按全串计算。两句之间未被区间覆盖的空格因此会使纯 AI 文档的字符覆盖率略低于 100%。",
           "",
           "每个来源的表格列出文档数、比例和分布的中位数 / 第 95 百分位。四维交叉表同时给出样本数、"
           "均值、极值及四分位数。文档总数含异常行。各类别计数、比例、长度及区间分布均只统计通过行校验的文档。"
           "抽查在每个已读来源的有效混合行中，以固定种子 20261208 和文档 ID 的 SHA-256 排序取前十篇。"
           "每篇全文用 ⟦AI⟧ 与 ⟦/AI⟧ 标出区间。抽查检查坐标、切片和还原，不能独立认定作者身份。",
           "",
           "完整交叉统计、文件指纹和异常行可按文档 ID 复核。"
           "[四维交叉表](stats/group_stats.csv) · [分语言统计](stats/split_language.csv) · "
           "[文件字节数、SHA-256 与固定下载链接](stats/files.csv) · [标注审计](stats/alignment_issues.csv) · "
           "[划分索引](stats/split_inventory.csv)", ""]
    for name, title in (("LLMTrace", "LLMTrace Detection"), ("DAMASHA", "DAMASHA / MAS"), ("OpAI", "OpAI-Bench")):
        repo, rev = RELEASES[name]
        samples, issues, gens, versions = audits[name]
        rows = [r for r in summary if r["dataset"] == name]
        raw_n = sum(r["documents"] for r in rows)
        s = [f"## {title}", "", f"发布版本 `{rev}`。固定版本的许可证声明和字段说明见"
             f"[发布数据卡](https://huggingface.co/datasets/{repo}/blob/{rev}/README.md)。"
             f"服务器源目录为 `/data/zhongxu/thinking-detection-paper/b_data/{name}/{rev}/`。", ""]
        if name == "LLMTrace":
            data_bytes = sum(int(f["bytes"]) for f in files if f["dataset"]==name and f["file"].endswith(".jsonl"))
            s += [f"三个 JSONL 共 {raw_n:,} 行，{data_bytes:,} 字节（{data_bytes/1e6:.2f} MB）。"
                  f"原始语言值为 eng、ru，覆盖 9 个英文领域、8 个俄文领域。去掉人写记录的 `model=human` 后，"
                  f"全部生成记录共有 {gens[0]} 个不同的模型字符串，其中混合记录有 {gens[1]} 个。"
                  "保留发布者的别名和版本名；论文所述 31 与混合子集的字符串数量一致。"
                  "标注字段为 ai_char_intervals，数据卡声明 Apache-2.0。"
                  "[论文](https://arxiv.org/abs/2509.21269) · [许可全文](https://www.apache.org/licenses/LICENSE-2.0)", "",
                  "英文 valid、test 单独判定。对填空提示中仅含一个占位且两侧原文逐字保留的行，"
                  "以两侧正文长度独立还原区间。俄文三个 split 都反复出现左端正确、右端多 4 字符，"
                  "包括几何上未越界的行。俄文及包含该批次的双语整份划分停用。详见下方门禁计数。", "",
                  "ID 为 LLMTrace/源划分/一基行号。下表按发布原表统计，包含异常行；en 限定两侧均为英文。", "",
                  topic_table(overlaps), "",
                  ("存在共享，已输出严格清单。" if any(x["shared_topics"] for x in overlaps) else
                   "两种范围、三对划分的非空组交集均为零，本次无需生成 _topic_disjoint 清单。"),
                  "纯人写校准可用 LLMTrace_train_en_human；英文 valid/test 的人写成员各自单列。", "",
                  "原始英文活动清单仅移除无效行。遇到共享 topic 时另存 _topic_disjoint 清单，"
                  "从英文 valid/test 去掉任一语言原始 train 出现过的组，再从 valid 去掉任一语言原始 test 的组。"
                  "严格清单排除缺失 topic；配套 _human 清单取相同成员中的纯人写稿。"
                  "[共享明细](stats/llmtrace_topic_overlap.csv)", ""]
        elif name == "DAMASHA":
            s += ["作者发布七个 CSV，共 2,892,089,316 字节（按发布文件树求和）；其中一份原始混写表与六份扰动表使用不同列。"
                  "数据卡元数据声明 CC-BY-4.0。论文把 MAS 描述为词元/片段定位任务，"
                  "原始表在 hybrid_text 中用内嵌的开闭标签标记 AI，另有 has_pair 标记，没有独立的逐字符标注列。"
                  "[发布文件树](https://huggingface.co/datasets/saiteja33/DAMASHA/tree/17061412e00ff91dd86ef2f05efe82b08ac3d669) · "
                  "[论文](https://aclanthology.org/2026.findings-eacl.326/) · "
                  "[许可全文](https://creativecommons.org/licenses/by/4.0/legalcode)", "",
                  "无扰动原表没有官方划分。有效行整体作为字符级、区间级外测；没有纯人写稿，"
                  "校准清单为空，不做文档级 1% / 5% 告警校准。逐行语言、领域、生成器未知。"
                  "原始标注为句级，训练时转换为 token 标签。字符和区间指标按句子边界解读，"
                  "不能据此验证词内任意位置的边界精度。[RMC 模型卡](https://huggingface.co/saiteja33/DAMASHA-RMC)", "",
                  "ID 为 DAMASHA/No_ADV/数据行号（不含表头，从 1 开始）。", ""]
        else:
            cal = next((m["documents"] for m in membership if m["path"]=="OpAI_calibration_human.txt"), 0)
            pf = [f["file"] for f in files if f["dataset"] == "OpAI" and f["file"].endswith(".parquet")]
            partitions = {sp: sum("/"+sp+"/" in f for f in pf) for sp in ("dev", "test", "train")}
            s += [f"作者仓库报告主基准 279,794 条。P02 在同一 revision 的 viewer/default 已核验 "
                  f"{len(pf)}/40 个 Parquet 分片，计 {raw_n:,} 条版本记录。其中 dev {partitions['dev']}/12，"
                  f"test {partitions['test']}/16，train {partitions['train']}/12。"
                  "消融配置另列于发布仓库。"
                  "English，四领域，生成器字段保留在 v0 上，表示该人写底稿所属的修订轨迹。"
                  "数据卡明确授予 Apache-2.0；源字段含 record_id、document_hash_id、句子及标签、"
                  "词元及标签、字符和词元区间。定位核验用 ai_spans_char 在原始 text 上重建 text_tagged，"
                  "另查坐标边界和文档 ID。"
                  "[论文](https://arxiv.org/abs/2606.06481) · [作者仓库](https://github.com/VILA-Lab/OpAI-Bench) · "
                  "[许可全文](https://www.apache.org/licenses/LICENSE-2.0)", "",
                  "修订百分比是按句数设定的目标。单篇的实际比例受句数取整影响。", "",
                  "| 版本 | 操作 | 目标句覆盖 | 实有记录 |", "|---|---|---:|---:|"]
            for v, (op, frac) in enumerate(zip(("原始人写", "润色", "改述", "风格改写", "压缩", "扩写", "风格改写", "改述", "润色"),
                                              (0, 15, 25, 40, 50, 60, 75, 90, 100))):
                s.append(f"| v{v} | {op} | {frac}% | {sum(n for (ver,_),n in versions.items() if ver==f'v{v}'):,} |")
            s += ["", f"外测使用通过校验的 test 行。纯人写校准取自 dev，共 {cal:,} 篇，"
                  "以全体原始 test 的来源组和正文 SHA-256 为排除集，再对候选按来源和正文各自去重。", "",
                  f"全量共 {n_ratios:,} 行的 ai_char_ratio 与按原串重算的字符占比相差超过 1e-7。"
                  "首轮 dev/test 共 3,040 行。能重建带标记正文的比例差异仅登记，保留有效行，以区间实算值为准。"
                  "[差异明细](stats/coverage_disagreements.csv)", "",
                  "原始 CSV 复核：九份完整 test CSV 与对应 Parquet 的 26,460 条记录在 ID、正文、带标签正文和字符区间上逐条一致。"
                  "另从固定版本 train/abstracts_gpt-5.4-nano.csv 的字节偏移 84,925,404 读到 opt-5e767680dad3e86eab4d；"
                  "正文长 1,853 个码点（UTF-16 也是 1,853 个单元），最后一段为 [1724,1854)。"
                  "该 CSV 全件在作者 Croissant 清单的 SHA-256 为 "
                  "`14e1c8a6ca00d6f5572e28c18f4011f35f5b45d24b0a86bf11f5ac5200039ee6`；首轮对此文件按字节范围取证。"
                  "[固定版本原表](https://huggingface.co/datasets/OpAI-Bench1/OpAI-Bench/blob/072c03c7051409346aaba05168d183cf6d863ee9/default/train/abstracts_gpt-5.4-nano.csv)", ""]
        s.extend(["| 来源划分 | 语言 | 原始 | 异常行 | 有效行 | 锚点比对数 | 重复起止偏差及次数 | 状态 |",
                  "|---|---|---:|---:|---:|---:|---|---|"])
        for g in decisions:
            if g["dataset"] == name:
                s.append(f"| {g['split']} | {g['language']} | {g['documents']:,} | {g['rejected']:,} | "
                         f"{g['valid']:,} | {g['anchored']} | {g['repeated_offsets']} | {g['status']} |")
        s.append("")
        s.extend([totals_table(rows), "", "下表每格依次为中位数和第 95 百分位。", "", distribution_table(rows), ""])
        if issues:
            s.extend(["### 可复核的异常行", ""])
            # Show all affected split/language combinations plus any distinct failure type.
            examples = {}
            for item in issues:
                typ = item["issue"]
                code = next((k for k in ("Invalid interval", "文档标签", "has_pair", "标签未闭合") if k in typ), typ.split(" 在原串")[0])
                examples.setdefault((item["split"], item["language"], code), item)
            for item in list(examples.values())[:12]:
                s.append(f"- `{item['doc_id']}`，{item['language']}，正文 {item['text_chars']} 字符。{item['issue']}。")
            s.append("")
        s.extend([f"### 固定种子抽查的 {len(samples)} 篇混合文档", ""])
        for _, doc_id, r in samples:
            marked = tagged(r.text, r.spans, "⟦AI⟧", "⟦/AI⟧")
            fence = "`" * max(3, 1 + max((len(m.group()) for m in re.finditer(r"`+", marked)), default=0))
            s.extend([f"**{doc_id}** · {r.split} · {r.lang} · {r.domain} · {r.generator} · "
                      f"正文 {len(r.text):,} 字符 · AI {len(r.spans)} 段 / {sum(b-a for a,b in r.spans):,} 字符",
                      "", f"{fence}text", marked, fence, ""])
        buf.extend(s)
    buf.extend(["## C-HAT-Bench（中文外测）", "",
                "**已找到作者发布的数据，数据许可未确认，中文外测停用。** 论文脚注链接到匿名仓库 C-HAT-240K。"
                "根目录列出 README、assets、data；根说明、下载说明和压缩包 manifest 都没有给出数据许可。"
                "匿名仓库记录源提交时间为 2026-10-09 07:12:33 UTC，未披露 Git commit ID。"
                "三份发布说明的 SHA-256 见文件清单。另以 HTTP HEAD 核实人写新闻 ZIP 可下载（200，1,628,969 字节）。本轮沿用首轮结论，未新增下载。"
                "[论文脚注](https://arxiv.org/html/2609.32770v1) · "
                "[作者仓库](https://anonymous.4open.science/r/anonymous-submission-D407/) · "
                "[下载清单](https://anonymous.4open.science/api/repo/anonymous-submission-D407/file/data/manifest.json)", "",
                "| 发布者的分组 | 清单记录数 |", "|---|---:|", "| 人写源文 | 5,000 |",
                "| 前缀续写 | 28,321 |", "| 区间填充 | 36,907 |", "| 改写 | 59,038 |",
                "| 提示生成 | 116,273 |", "| 合计 | 245,539 |", "",
                "清单共 45 个 ZIP，覆盖新闻、法律、问答、百科、文学。人写 5,000 是作者的清单数。"
                "本次没有可用的中文校准 ID、抽查正文或独立复算的中文分布。LLMTrace 和 OpAI 未发布中文划分，"
                "DAMASHA 缺少逐条语言字段。", ""])
    write_results(report, decisions, membership, overlaps, n_ratios)
    (report/"数据卡.md").write_text("\n".join(buf), encoding="utf-8")


def write_results(report, gates, membership, overlaps, n_ratios):
    from collections import Counter
    rejected = Counter()
    for row in gates:
        rejected[row["dataset"]] += row["rejected"]
    lines = ["# P02 修订执行结果", "",
             "按 0.1 节复核后，英文开发集与三份测试清单可用。异常 ID 按来源保存在标注审计中。", "",
             "| 来源 | 本次识别的异常行 | 用途及限制 |", "|---|---:|---|",
             f"| LLMTrace | {rejected['LLMTrace']:,} | 英文开发、测试与纯人写校准；俄文及双语合并划分停用 |",
             f"| DAMASHA / MAS | {rejected['DAMASHA']:,} | 无扰动原表有效行整体外测，仅作字符级和区间级评测 |",
             f"| OpAI-Bench | {rejected['OpAI']:,} | 主配置 40/40 份，官方 test 外测，dev 纯人写独立校准 |",
             "| C-HAT-Bench | 未处理 | 数据许可未明确，中文外测维持停用 |", "",
             "### 活动划分与 topic_id 泄漏检查", "", topic_table(overlaps), "",
             ("共享组已按 train、test、valid 优先级隔离，原清单同时保留。" if any(r["shared_topics"] for r in overlaps)
              else "全语言和仅英文的三对划分均无共享非空 topic_id，本轮没有生成重复的 _topic_disjoint 清单。"), "",
             "| 根目录清单 | 文档数 | 状态 |", "|---|---:|---|"]
    for row in membership:
        lines.append(f"| [{row['path']}](splits/{row['path']}) | {row['documents']:,} | {row['status']} |")
    lines += ["", "### 异常判定与校准", "",
              "每个预定划分单独检查。异常率须严格低于 1%，且未发现系统性错位，才发布其有效行。"
              "LLMTrace 英文 train、valid、test 的人写成员各自单列，使用 train 人写清单校准可与开发及测试行隔离。"
              "俄文单缺口样本在两侧原文可逐字还原时反复出现右端多 4 字符。首轮 116 条几何或类别异常仍保留，"
              f"本轮又识别 {rejected['LLMTrace']-116} 条范围内的边界错位。", "",
              f"OpAI 的 {n_ratios:,} 条比例差异只记录，以可重建的区间为准。"
              "校准候选按固定种子排序，对来源组和正文 SHA-256 分别去重，并排除官方完整 test 中出现过的组或正文。", "",
              "DAMASHA 无官方划分和可确认的纯人写稿，校准清单为空，不做文档级 1% / 5% 告警。"
              "原始句级标注在训练时转为 token 标签，字符级和区间级结果按句子边界解读。", "",
              "[数据卡](数据卡.md) · [逐划分判定](stats/split_decisions.csv) · [异常 ID](stats/alignment_issues.csv) · "
              "[比例差异](stats/coverage_disagreements.csv) · [基线清单](基线清单.md)", ""]
    output = report/"实验结果.md"
    if output.exists():
        old = output.read_text()
        if "## 评测口径" in old:
            lines.extend([old[old.index("## 评测口径"):].split("## 执行与验证")[0].rstrip(), ""])
    test_log = report.parents[2]/"logs/P02-revised-pytest.log"
    result = test_log.read_text().strip().splitlines()[-1] if test_log.exists() else "尚无本轮测试记录"
    lines += ["## 执行与验证", "",
              f"school CPU 运行，pytest 含评测模块测试与数据准备测试，结果为 **{result}**。"
              "作业使用 CUDA_VISIBLE_DEVICES 为空、nice 10、OMP_NUM_THREADS=8 和 MKL_NUM_THREADS=8。"
              "顺序下载分片，低磁盘优先级运行。未执行神经网络推理或训练。"]
    output.write_text("\n".join(lines)+"\n")
