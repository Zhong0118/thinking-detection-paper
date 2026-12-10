"""Write the pre-score records on school. Final analysis owns the result tables."""
import json
import os
from pathlib import Path

root = Path(os.environ["BASE_DIR"])/"runs/P01"
report = root/"report"
llama = "[Meta Llama 3，Training Data](https://github.com/meta-llama/llama3/blob/main/MODEL_CARD.md#training-data)"
falcon = "[Falcon-7B，Training Data](https://huggingface.co/tiiuae/falcon-7b/blob/ec89142b67d748a1865ea4451372db8313ada0d8/README.md#training-data)；[Instruct，Training Data](https://huggingface.co/tiiuae/falcon-7b-instruct/blob/8782b5c5d8c9290412416618f36a133653e85285/README.md#training-data)"
records = [
    ("D1", "Llama 3 基座使用公开来源的 15T+ token，指令版另用公开指令数据与逾千万条人工标注样本。作者未公开可逐条核验的清单。", "未知","未知",llama),
    ("D2", "Falcon 基座使用 RefinedWeb 等语料，含 Reddit 等对话数据，指令版另用 250M token 的混合语料。无逐条清单。","未知","未知",falcon),
    ("D3","与 D2 共用 Falcon 权重。","未知","未知",falcon),
    ("D4","与 D1 共用 Llama 3 权重。","未知","未知",llama),
    ("S1","Desklib 模型卡的 datasets 字段列出 liamdugan/raid，未指定 split。按 §3.4 登记重叠。","已知重叠","未知","[模型卡元数据](https://huggingface.co/desklib/ai-text-detector-v1.01/blob/5fdea974cd4287c61674951ec78803aa274e2fb7/README.md#L1-L10)"),
    ("S2","DACTYL 的六个领域包括推文、评论、摘要、新闻、学生作文和创意写作。分类器使用作者的 training split。作者未提供与本轮题单逐条对照的数据。","未知","未知","[模型卡 Training Configuration](https://huggingface.co/ShantanuT01/dactyl-modernbert-base-finetuned/blob/7421a83052fd234bff0405ce413792fd33e1c2bc/README.md)；[论文第 3 章 Dataset Design](https://arxiv.org/html/2508.00619v1#S3)；[作者数据与代码](https://github.com/ShantanuT01/DACTYL/tree/4e7c9df09448dac78737bdb040d55cfc2837ab2e#datasets)"),
    ("S3（跳过）","适配器仓库受限，未启用官方鉴权，训练清单未核实。","未知","未知","[模型仓库](https://huggingface.co/DominikMacko/mdok)"),
]
(report/"数据暴露台账.md").write_text("# 部署型检测器的数据暴露\n\n|检测器|已知训练数据|RAID|HC3|来源|\n|---|---|---|---|---|\n"+"".join("|"+"|".join(r)+"|\n" for r in records))
head = "G1=待计算；G2-路径1=待计算；G2-路径2=待计算；G2-W300一致=待计算；暴露敏感性=待计算；痕迹敏感性=待计算；G3(RAID): D=—, Δ2=—, Δ3=—, Δ4=—, M=—（R2=—, R3=—, R4=—）；G3(HC3): D=—, Δ2=—, Δ3=—, Δ4=—, M=—（R2=—, R3=—, R4=—）"
changes = [
"HC3 先作 Moses 去分词并合并缩写，剔除占位符，检查三类痕迹，以减少格式混杂。",
"RAID 分域扫描三类痕迹及 WikiText 标记，任一项超过 5% 暂停相关步骤。",
"废止首轮 HC3 题单，改为全池洗牌，按题目审阅和顺位替换。",
"停机按依赖传播，独立准备可继续。",
"第三方仓库迁至 /data 并保留软链接，清理首轮 pip 临时目录。",
"清洗后判 W150 资格，校准排除预热题。安装优先使用国内镜像，vLLM 以 1200 秒为限。",
"取消 OFF 筛选，天花板和地板只作标注。",
"配对比较限制在各自的共同题目上。",
"先为校准保留至少 1500 条，再从 W150 去重池拆人写测试集；自然全长沿用此划分。",
"建立暴露台账，另算移除已知重叠组合的门禁。",
"保留 ON100-B 答案以供原配和交叉打分。",
"白盒分数与 Δℓ 使用原始答案 token id 窗口，TPR 使用清洗窗口。",
"机理以分数差为主，D 的区间排除零才报告收回比例。",
"预热同跑 OFF 与 ON100，记录吞吐、耗时和显存，按预先指定顺序裁剪。"]
deviations = "## 7. 偏差记录\n\n2026-12-08 首次生成和打分前冻结。\n\n"+"\n".join(f"- §0.{2 if i<6 else 3} 第 {i+1 if i<6 else i-5} 条　{v}" for i,v in enumerate(changes))
for i,change in enumerate([
    "wiki 标点前空格多来自 Wikipedia 模板内容删除；news、books 多为排版或手误。",
    "主分析保留三个域的原样文本。仅豁免 wiki 全文标点前空格的 5% 停机线。",
    "清洗后按 W150、W300 检测标点前空格、词间多空格和空括号类标记；人写逐条登记，AI 分条件报告。",
    "另以 W150 空洞标记过滤两个数据集的人写校准及测试文本，保留 AI，重新估阈值、误报率和配对门禁，仅作敏感性报告。",
    "W300 的 RAID 合并阈值主要由 news、books 决定，wiki 只报告可用校准数。",
    "第二轮按 §9.6 因 wiki 全文标点前空格 94/1779 停机。12-08 用户在 RAID 抽题前、未看任何检测分数时批准上述处理。"],1):
    deviations+=f"\n- §0.4 第 {i} 条　{change}"
lines=["## 1. 数据与样本量","|数据集|域|人写校准 W150|人写测试|测试题|预热题|\n|---|---|---:|---:|---:|---:|"]
for p in sorted((root/"splits").glob("*-stats.json")):
    for d in json.loads(p.read_text())["domains"]:
        lines[-1]+= "\n|{dataset}|{domain}|{calibration_W150}|{human_test}|{test}|{warm}|".format(**d)
for p in sorted((root/"splits").glob("*-traces.json")):
    d=json.loads(p.read_text())
    lines.append(f"{d['dataset']} {d['domain']}，分母 {d['n']}。"+"，".join(f"{k} {v}/{d['n']}（{d['rates'][k]:.3%}）" for k,v in d["counts"].items())+"。")
    failures = [k for k, rate in d["rates"].items() if rate > d["limit"] and (d["dataset"],d["domain"],k)!=("RAID","wiki","punctuation")]
    if failures:
        lines.append(f"**§9.6 停机**　{d['dataset']} {d['domain']} 的 {', '.join(failures)} 痕迹率超过 {d['limit']:.0%}。"
                     "暂停该数据集的后续处理及依赖它的门禁。环境安装与模型下载可独立继续。")
for path in sorted((root/"splits").glob("*-hole-counts.json")):
    for split,domains in json.loads(path.read_text()).items():
        for domain,counts in domains.items():
            msg="，".join(f"{w} {a}/{n}" for w,(a,n) in counts.items())
            lines.append(f"{path.name.split('-')[0]} {domain} {split} 空洞标记命中/窗口合格：{msg}。")
raid_counts=root/"splits/RAID-hole-counts.json"
if raid_counts.is_file():
    n=json.loads(raid_counts.read_text())["calibration"]["wiki"]["W300"][1]
    lines.append(f"RAID wiki W300 分域阈值：人写不足（n={n}）。合并校准以 news、books 为主。")
ref=root/"splits/hole-reference.json"
if ref.exists():
    for domain,ws in json.loads(ref.read_text()).items():
        lines.append(f"§0.4 复核 {domain}："+ "，".join(f"{w} {a}/{n}" for w,(a,n) in ws.items())+"。")
results=report/"实验结果.md"
if not results.exists() or results.read_text().startswith("G1=待计算；"):
    results.write_text("\n\n".join([head,*lines,*[f"## {s}\n\n待计算。" for s in ("2. 生成质量","3. 部署型检测","4. 白盒机理","5. Δℓ","6. 稳健性")],deviations,"## 8. 已知局限\n\n同源人写拆分仅估计抽样误差。网络预训练语料可能包含 BBC、Wikipedia 或 Reddit 文本。"])+"\n")
rows=["|域|题号|题目|替换原因|","|---|---|---|---|"]
for p in sorted((root/"splits").glob("*-replacements.jsonl")):
    for line in p.read_text().splitlines():
        d=json.loads(line); rows.append("|"+"|".join(str(d[k]).replace("|","／").replace("\n"," ") for k in ("domain","qid","title","reason"))+"|")
cp=report/"检查点1_预热.md"
before=cp.read_text().partition("## 替换题")[0] if cp.exists() else "# 检查点 1\n\n"
cp.write_text(before+"## 替换题\n\n"+"\n".join(rows)+"\n")
