import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from generate import RUN, rows

REPORT=RUN/"report"


def table(name,records):
    if not records:return "未计算。"
    fields=list(dict.fromkeys(k for r in records for k in r))
    with (REPORT/"tables"/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(records)
    def show(v):
        if isinstance(v,float):return f"{v:.4f}"
        if isinstance(v,list):return "["+", ".join(show(x) for x in v)+"]"
        return str(v) if v is not None else "—"
    return "\n".join(["|"+"|".join(fields)+"|","|"+"|".join(["---"]*len(fields))+"|"]+
                     ["|"+"|".join(show(r.get(k)).replace("|","／") for k in fields)+"|" for r in records])


def gate_header(data):
    yes=lambda x:"—" if x is None else ("是" if x else "否")
    g=data["gate"]
    main_head=f"G1={g['G1']}；G2-路径1={yes(bool(g['path1']))}；G2-路径2={yes(bool(g['path2']))}；G2-W300一致={yes(g['W300'])}；暴露敏感性={yes(data['exposure_consistent'])}"
    main_head+="；痕迹敏感性="+yes(data["trace_consistent"])
    mechanism=data.get("mechanism",{})
    for ds in ("RAID","HC3"):
        m=mechanism.get(ds,{}).get("W150",{}).get("W1",{}).get("contrasts",{})
        def val(k):return f"{m[k]['value']:.4f}" if k in m else "—"
        main_head+="；G3("+ds+"): "+", ".join(f"{label}={val(k)}" for label,k in (("D","D"),("Δ2","delta2"),("Δ3","delta3"),("Δ4","delta4"),("M","M")))
        main_head+="（"+", ".join(f"R{i}={val('R'+str(i))}" for i in (2,3,4))+"）"
    return main_head


def main():
    data=json.loads((REPORT/"metrics.json").read_text())
    previous=(REPORT/"实验结果.md").read_text()
    dev=previous.split("## 7. 偏差记录",1)[1]
    (REPORT/"tables").mkdir(exist_ok=True);figs=REPORT/"figs";figs.mkdir(exist_ok=True)
    yes=lambda x:"—" if x is None else ("是" if x else "否")
    g=data["gate"]
    mechanism=data.get("mechanism",{})
    main_head=gate_header(data)
    lines=[main_head,"## 1. 数据与样本量",previous.split("## 1. 数据与样本量")[1].split("## 2. 生成质量")[0].strip()]
    with (REPORT/"tables/generation_quality.csv").open() as f:quality=list(csv.DictReader(f))
    count_fields=("dataset","condition","n","not_natural_rate","short_150","excluded_150","excluded_rate_150",
                  "short_300","excluded_300","excluded_rate_300")
    lines.append(table("window_exclusions",[{k:r[k] for k in count_fields} for r in quality]))
    lines+=["## 2. 生成质量",table("quality",quality),"## 3. 部署型检测主表"]
    values=[];pairs=[];robust=[];delta=[]
    for ds,windows in data["deployment"].items():
        for w,by in windows.items():
            for det,r in sorted(by["detectors"].items()):
                for c,t in r["conditions"].items():
                    row=dict(dataset=ds,window=w,detector=det,condition=c,**t,common=r["n_common"],
                             paired_off=r["off"],paired_on=r["on"],delta=r["delta"],ci=r["ci"],calibration=r["calibration_n"],
                             threshold=r["threshold"],fp=r["fp"],human_test=r["human_n"],fpr=r["fpr"],fpr_ci=r["fpr_ci"],
                             exposure=r["exposure"],baseline=r["baseline"])
                    (values if w=="W150" else robust).append(row)
                if w=="W150":delta.append((ds+" "+det,r["delta"],r["ci"]))
            for k,r in by["pairs"].items():pairs.append(dict(dataset=ds,window=w,pair=k,**r))
    lines+=[table("deployment_W150",values),table("all_pairs",pairs)]
    sizes=range(len(delta));plt.figure(figsize=(8,4.5))
    for i,(name,v,(lo,hi)) in enumerate(delta):
        plt.bar(i,v*100,color="#5181ac");plt.vlines(i,lo*100,hi*100,color="black")
    plt.xticks(list(sizes),[r[0] for r in delta],rotation=45,ha="right");plt.ylabel("ON100 minus OFF (percentage points)")
    plt.axhline(0,color="black",lw=.6);plt.tight_layout();plt.savefig(figs/"delta_tpr.png",dpi=180);plt.close()
    lines+=["## 4. 白盒机理与剂量"]
    contrasts=[];dose=[];aux=[];changed=[];g3=[];prompt_tpr=[]
    for ds,windows in mechanism.items():
        for w,dets in windows.items():
            for d,r in dets.items():
                for c,n in r["raw_changed"].items():changed.append(dict(dataset=ds,window=w,detector=d,condition=c,n_changed=n))
                if d=="W1":
                    z=r["contrasts"]
                    g3.append(dict(dataset=ds,window=w,R2_at_least_half=z["R2"]["value"]>=.5 if "R2" in z else None,
                                   R2_minus_R3_significant_positive=z["R2-R3"]["ci"][0]>0 if "R2-R3" in z else None))
                for k,v in r["contrasts"].items():contrasts.append(dict(dataset=ds,window=w,detector=d,contrast=k,**v))
                for c,v in r["prompt_tpr"].items():prompt_tpr.append(dict(dataset=ds,window=w,detector=d,condition=c,**v))
                for c,v in r["dose"].items():dose.append(dict(dataset=ds,window=w,detector=d,condition=c,**v))
                if r["aux"]:aux.append(dict(dataset=ds,window=w,detector=d,**r["aux"]))
    lines+=[table("mechanism",contrasts),table("g3",g3),table("raw_changed",changed),table("prompt_tpr",prompt_tpr),table("dose",dose),"## 5. Δℓ",table("delta_loglik",aux),"## 6. 稳健性",
            "自然全长沿用 W150 合格去重池的人写测试集和校准集。",table("robustness",robust),table("raid_domain_thresholds",data.get("raid_domain_thresholds",[])),
            "W300 的 RAID 合并阈值主要由 news 和 books 决定。",
            table("gate_sensitivity",[dict(analysis=name,G1=gate["G1"],G2_path1=yes(bool(gate["path1"])),
                        G2_path2=yes(bool(gate["path2"])),W300=yes(gate["W300"]))
                  for name,gate in (("主分析",g),("去已知重叠",data["without_overlap"]),("去人写空洞标记",data["trace_gate"]))]),
            "按 W150 空洞标记过滤人写后的门禁："+json.dumps(data["trace_gate"],ensure_ascii=False),
            table("trace_sensitivity",[dict(dataset=ds,window=w,detector=d,threshold=r["threshold"],fp=r["fp"],n=r["human_n"],fpr=r["fpr"],ci=r["fpr_ci"])
                  for ds,win in data["trace_filtered"].items() for w,tab in win.items() for d,r in tab["detectors"].items()]),
            "移除已知重叠后的门禁："+json.dumps(data["without_overlap"],ensure_ascii=False),"## 7. 偏差记录"+dev]
    for label in ("contexts","dose","think_length"):
        fig,ax=plt.subplots(figsize=(6.4,4.2))
        if label=="dose":
            fig.set_size_inches(10,4.2)
            ax.remove()
            ax,ax_tpr=fig.subplots(1,2)
        for ds in ("RAID","HC3"):
            r=mechanism.get(ds,{}).get("W150",{}).get("W1",{})
            if label=="contexts":
                pts=[(i,r["contrasts"][f"ON100_C{i}"]) for i in range(5) if f"ON100_C{i}" in r.get("contrasts",{})]
                for i,v in pts:ax.vlines(i,*v["ci"],lw=1)
                ax.plot([i for i,v in pts],[v["value"] for i,v in pts],"o-",label=ds);ax.set(xlabel="Context",ylabel="W1 score",xticks=range(5),xticklabels=[f"C{i}" for i in range(5)])
            elif label=="dose":
                for k in ("C1","C2"):
                    pts=[v[k] for c,v in r.get("dose",{}).items() if k in v];pts.sort(key=lambda z:z["mean_length"])
                    ax.plot([v["mean_length"] for v in pts],[v["score"] for v in pts],"o-",label=ds+" "+k)
                ax.set(xlabel="Actual thought length (tokens)",ylabel="W1 score")
                pts=sorted((v for v in r.get("dose",{}).values() if "tpr_C1" in v),
                           key=lambda v:v["tpr_mean_length"])
                ax_tpr.plot([v["tpr_mean_length"] for v in pts],[100*v["tpr_C1"] for v in pts],"o-",label=ds)
                ax_tpr.set(xlabel="Actual thought length (tokens)",ylabel="W1 C1 TPR (%)")
            else:
                x=[z["think_tokens"] for p in (RUN/f"generations/test/{ds}/ON100").glob("*.jsonl") for z in rows(p)]
                if x:ax.hist(x,bins=20,alpha=.5,label=ds)
                ax.set(xlabel="ON100 thought length (tokens)",ylabel="Questions")
        if label=="dose":ax_tpr.legend()
        ax.legend();fig.tight_layout();fig.savefig(figs/(label+".png"),dpi=180);plt.close(fig)
    (REPORT/"实验结果.md").write_text("\n\n".join(lines)+"\n")
if __name__=="__main__":main()
