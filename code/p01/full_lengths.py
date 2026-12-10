"""Count Falcon input IDs for all full-length deployment inputs before model scoring."""
import csv
from collections import defaultdict
from transformers import AutoTokenizer

from deploy import corpus,MODELS
from generate import RUN,rows

report=RUN/"report"
tok=AutoTokenizer.from_pretrained(MODELS/"falcon-7b",local_files_only=True)
summary=[]
for ds in ("RAID","HC3"):
    groups=defaultdict(list)
    for row in corpus(ds,"main",["full"],["calibration","human_test","OFF","ON100","ON50","ON25"]):
        ids=tok(row["text"],return_attention_mask=False,return_token_type_ids=False,verbose=False).input_ids
        groups[row["condition"]].append((len(ids),row["natural"]))
    for c,items in groups.items():
        summary.append(dict(dataset=ds,condition=c,inputs=len(items),over_2048=sum(n>2048 for n,_ in items),
                            eligible=sum(ok for _,ok in items),eligible_over_2048=sum(n>2048 and ok for n,ok in items),
                            max_input_tokens=max(n for n,_ in items)))
path=report/"tables/falcon_full_lengths.csv"
with path.open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=summary[0]);writer.writeheader();writer.writerows(summary)
limited=[r for f in sorted((RUN/"generations/test/RAID/OFF").glob("*.jsonl"))
         for r in rows(f) if not r["natural"]]
assert [(r["domain"],r["answer_tokens"],r["finish_reason"]) for r in limited]==[("wiki",1024,"length")]
p=report/"实验结果.md"
s=p.read_text().split("\n### 截断与输入长度",1)[0].rstrip()
s+="\n\n### 截断与输入长度\n\nRAID OFF 的 wiki 域有 1 条达到 1,024 个答案 token，未自然结束，W150、W300 和自然全长的共同题目比较均排除该题。\n\n"
for ds in ("RAID","HC3"):
    t=[r for r in summary if r["dataset"]==ds]
    s+=f"{ds} 自然全长 D2 输入超过 2,048 token：{sum(r['over_2048'] for r in t)}/{sum(r['inputs'] for r in t)}；自然结束的分析样本中 {sum(r['eligible_over_2048'] for r in t)}/{sum(r['eligible'] for r in t)}。\n\n"
p.write_text(s.rstrip()+"\n")
