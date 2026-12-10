import csv
import json
import random
import re
from pathlib import Path
import numpy as np

from generate import RUN,MODEL,rows,decode
from text_ops import HOLES,clean,seed_for,trace_counts,TRACES,repetition,window


def main():
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    table=[]; samples={"ON25":[],"ON50":[]}
    for ds in ("RAID","HC3"):
        for cond in ("OFF","ON100","ON100-B","ON50","ON25"):
            items=[r for f in sorted((RUN/f"generations/test/{ds}/{cond}").glob("*.jsonl")) for r in rows(f)]
            if not items:continue
            if len({r["qid"] for r in items})!=300: raise ValueError(f"Incomplete {ds} {cond}")
            cleaned=[clean(r["answer"]) for r in items]; texts=[t for t,_ in cleaned]
            lens=[len(t.split()) for t in texts]
            row=dict(dataset=ds,condition=cond,n=len(items),natural=sum(r["natural"] for r in items),
                     words_p10=np.quantile(lens,.1),words_median=np.median(lens),words_p90=np.quantile(lens,.9),
                     empty=sum(not s for s in texts), format_removed_gt2=sum(v>.02 for _,v in cleaned),
                     clearly_non_english=sum(bool(t) and sum("a"<=ch.lower()<="z" for ch in t)<.5*max(1,sum(ch.isalpha() for ch in t)) for t in texts))
            for n in (3,4):row[f"repeat_{n}"]=np.mean([repetition(t,n) for t in texts])
            for n in (150,300):
                spans=[s for t in texts if (s:=window(t,n)) is not None]
                row[f"hole_denominator_{n}"]=len(spans)
                for name,pattern in HOLES.items():
                    row[f"hole_{name}_{n}"]=sum(bool(pattern.search(s)) for s in spans)/len(spans) if spans else None
                row[f"short_{n}"]=sum(l<n for l in lens)
                row[f"excluded_{n}"]=sum(l<n or not r["natural"] for r,l in zip(items,lens))
                row[f"excluded_rate_{n}"]=row[f"excluded_{n}"]/len(items)
            row["not_natural_rate"]=1-row["natural"]/len(items)
            for k,c in trace_counts(texts,list(TRACES)[:3]).items():row["trace_"+k]=c/len(texts)
            table.append(row)
            if cond in samples:samples[cond].extend(items)
    out=RUN/"report/tables";out.mkdir(exist_ok=True)
    with (out/"generation_quality.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=table[0]);writer.writeheader();writer.writerows(table)
    if all(len(v)==600 for v in samples.values()):
        lines=["# 截断续写人工抽检"]
        for cond,pool in samples.items():
            for r in random.Random(seed_for("manual",cond)).sample(sorted(pool,key=lambda x:x["qid"]),10):
                tail="\n".join(decode(tok,r["think_ids"]).rstrip().splitlines()[-3:])
                lines.extend([f"## {cond} · {r['dataset']} · {r['qid']}","思考链末三行","~~~text\n"+tail+"\n~~~","答案",r["answer"]])
        (RUN/"report/人工抽检_20条.md").write_text("\n\n".join(lines))
if __name__=="__main__":main()
