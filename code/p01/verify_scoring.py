"""Verify all §10 files and the complete score key sets on school."""
import csv
import json
import sys

import numpy as np
from deploy import corpus
from generate import RUN, rows

stage=int(sys.argv[1])
dets=("D1","D2","D3","D4","S1","S2")
primary=("calibration","human_test","OFF","ON100")
conditions=primary if stage==1 else (*primary,"ON50","ON25")
windows=("W150",) if stage==1 else ("W150","W300","full")
report=RUN/"report"
m=json.loads((report/"metrics.json").read_text())
for ds in ("RAID","HC3"):
    expected={(r["qid"],r["condition"],r["window"]) for r in corpus(ds,"main",windows,conditions)}
    for det in dets:
        seen=[]
        for p in (RUN/f"scores/main/{ds}/{det}").glob("*.jsonl"):
            for r in rows(p):
                if r["window"] in windows and r["condition"] in conditions:
                    assert np.isfinite(r["score"]), (ds,det,r["qid"])
                    seen.append((r["qid"],r["condition"],r["window"]))
        assert len(seen)==len(expected) and set(seen)==expected,(ds,det,len(seen),len(expected))
    for w in windows:
        assert set(m["deployment"][ds][w]["detectors"])==set(dets)
        with np.load(RUN/f"bootstrap/{ds}-{w}.npz") as f:
            assert all(f[d].shape==(2000,1,2) for d in dets)
    if stage==1:continue
    gen={c:{r["qid"] for p in (RUN/f"generations/test/{ds}/{c}").glob("*.jsonl") for r in rows(p) if r["natural"]} for c in ("OFF","ON100","ON100-B","ON50","ON25")}
    for c in primary[:2]:gen[c]={r["qid"] for r in rows(RUN/f"splits/{ds}-{c}.jsonl")}
    assigned={(c,q) for c,keys in gen.items() for q in keys}
    for w in ("W150","W300"):
        for det in ("W1","W2","W3"):
            seen=set()
            for p in (RUN/f"whitebox/{det}/{ds}/{w}").glob("*.json"):
                item=json.loads(p.read_text());seen.add((item["condition"],item["qid"]))
                for s in item["scores"]:
                    assert np.isfinite(s["score"])
                    if det=="W1" and s["context"] in ("C1","C2"):
                        assert len(s["token_logp"])==s["tokens"]-1
            assert seen==assigned,(ds,w,det,len(seen),len(assigned))
            assert m["mechanism"][ds][w][det]["contrasts"]["D"]["n"]>0
        assert m["mechanism"][ds][w]["W1"]["contrasts"]["M"]["n"]>0
        assert m["mechanism"][ds][w]["W1"]["aux"]["n"]>0
if stage==6:
    for p in ("实验结果.md","人工抽检_20条.md","检查点1_预热.md","数据暴露台账.md","env.md",
              "figs/delta_tpr.png","figs/contexts.png","figs/dose.png","figs/think_length.png",
              "tables/generation_quality.csv","tables/falcon_full_lengths.csv","tables/trace_sensitivity.csv"):
        assert (report/p).stat().st_size>0,p
    assert len(list(csv.DictReader((report/"tables/generation_quality.csv").open())))==10
print("Verified stage",stage)
