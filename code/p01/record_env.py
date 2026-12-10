"""Refresh the small environment report from completed artifacts on school."""
import inspect
import json
import os
import platform
from pathlib import Path

from text_ops import MASTER_SEED, SUFFIX, clean, detokenize, seed_for, window


root = Path(os.environ["BASE_DIR"])
run = root / "runs/P01"
report = run / "report/env.md"
marker = "\n## 实施记录\n"
sections = [
    report.read_text().split(marker, 1)[0].rstrip() + "\n" + marker,
    "执行单原文在开工时保持原样。用户在本次会话明确指示执行，并确认可使用当前有常驻图形进程的两张卡。"
    "启动时账号 jzx 的 Xorg、GNOME Shell、Firefox 仅有 G 类条目。使用 GPU 前继续检查其他进程。",
    f"独立环境目录为 {root}/envs/p01。服务器 {platform.platform()}。"
    "依赖源依次尝试阿里云、中科大、官方 PyPI。缓存与大临时文件位于 /data。",
    "已阅读 S2 的作者模型卡及 ShantanuT01/DACTYL 的 README。作者列出分类器集合，"
    "未明确推荐替换本单的 ModernBERT 分类器。S3 缺少已获人工审批和本轮 token 使用确认，按条件项跳过。",
    "### 种子与取样",
    f"主种子 {MASTER_SEED}。按下列函数派生 31 位整数种子。题目确定顺序后用 Python random.Random 独立抽样。"
    "全池洗牌的派生字段为 test、数据集、域，预热接续测试顺序。生成的派生字段为 generation、题号、条件。"
    "RAID 分域抽 100 个测试标题与 10 个预热标题。HC3 以题目原文为键，各取词数最长的人写回答，"
    "并列时取原文件先出现的回答。预热题与测试题互斥。人写池排除测试题和预热题，按清洗后 SHA-256 去重，仅在 W150 合格池内划分。",
    "~~~python\n" + inspect.getsource(seed_for).rstrip() + "\n~~~",
    "人写测试拆分使用 human_test、数据集、域。RAID 每域等量，最多 333 条，共 999 条；HC3 最多 1000 条。"
    "冒烟用 smoke、gpt4 或 human。联合重抽使用 joint-bootstrap、数据集、窗口以及参与比较的检测器。"
    "机理区间使用 mechanism、数据集、窗口、检测器、对比名。人工抽检使用 manual、条件。",
    "D1、D2 对超过 2,048 个输入 token 的文本保留完整模型前向，在 CPU 上按原精度运行同一官方解析统计函数。",
    "### 白盒答案位置",
    "D2 自然全长输入超过 2,048 token 时，以每块 256 个 token 前向，保留全部前缀 KV 缓存，按原顺序拼接 logits 后计算同一解析统计量。",
    "所有上下文只对答案的第 2 至末尾 token 打分。C0 的第一个答案 token 没有前文；C1–C4 同样排除该位置。",
    "### 清洗与窗口",
    "字符删除比例以原始 Unicode 字符数为分母。W150、W300 截至第 N 个非空白词末尾。",
    "~~~python\n" + inspect.getsource(detokenize) + "\n" + inspect.getsource(clean) + "\n" + inspect.getsource(window).rstrip() + "\n~~~",
    "### 用户消息",
    "单条 user 消息，原始模板填入标题或 HC3 题目后，追加两个换行和统一后缀。",
    "~~~text\n" + SUFFIX + "\n~~~",
]
for dataset in ("HC3", "RAID"):
    stats = run / f"splits/{dataset}-stats.json"
    if stats.exists():
        data = json.loads(stats.read_text())
        if dataset == "RAID":
            for domain, template in data["templates"].items():
                sections.extend((f"#### RAID {domain}", "~~~text\n" + template + "\n~~~"))
        sections.extend((f"#### {dataset} 样本量", "~~~json\n" + json.dumps(
            data["domains"], ensure_ascii=False, indent=2) + "\n~~~"))
sections.extend(("### 输入文件 SHA-256",
                 "~~~text\n" + "".join(p.read_text() for p in sorted((root / "data/p01").glob("*.sha256"))) + "~~~"))
revs = run / "revisions"
if revs.exists():
    sections.extend(("### 已完成下载的 revision",
                     "~~~text\n" + "".join(f"{p.stem} {p.read_text()}" for p in sorted(revs.glob("*.txt"))) + "~~~"))
packages = run / "packages.txt"
if packages.exists():
    sections.extend(("### 独立环境包版本", "~~~text\n" + packages.read_text() + "~~~"))
previous = run / "history/wiki-stop/env.md"
if previous.is_file():
    previous_sha = next(line for line in previous.read_text().splitlines() if line.startswith("- 执行单 SHA-256："))
    sections.extend(("## 第二轮历史记录", previous_sha, "2026-12-08 RAID wiki 全文标点前空格为 94/1779，按当时 §9.6 暂停。§0.4 在 RAID 抽题及全部检测打分前获批。"))
history = run / "history/first/env.md"
if history.exists():
    sections.extend(("## 第一轮历史记录", history.read_text()))
tmp = report.with_suffix(".tmp")
tmp.write_text("\n\n".join(sections).rstrip() + "\n")
tmp.replace(report)
