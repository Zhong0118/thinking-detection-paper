"""Paired white-box contrasts, original/crossed samples, and auxiliary correlations."""
import json
from itertools import combinations
import numpy as np
from scipy.stats import rankdata,spearmanr

from generate import RUN,rows
from statistics_p01 import boot,interval,REPS,get_values
from text_ops import repetition,seed_for,clean


def summarize(ds,w,det):
    cols={};logp={};lengths={};changed={};bootraw={}
    for f in (RUN/f"whitebox/{det}/{ds}/{w}").glob("*.json"):
        r=json.loads(f.read_text());q=r["qid"];c=r["condition"];lengths[c,q]=r["think_tokens"]
        if r["raw_window_changed"] is not None:changed.setdefault(c,[]).append(r["raw_window_changed"])
        for s in r["scores"]:
            cols.setdefault((c,s["context"],s["version"]),{})[q]=s["score"]
            if s["version"]=="raw" and c=="ON100" and "token_logp" in s: logp[q,s["context"]]=s["token_logp"]
    out={};raw={}
    def pair(label,selectors,operation,version="raw"):
        arrays=[cols.get((*sel,version),{}) for sel in selectors]
        ids=sorted(set.intersection(*(set(a) for a in arrays)))
        if not ids:return None
        matrix=np.array([[a[q] for q in ids] for a in arrays]);rng=np.random.default_rng(seed_for("mechanism",ds,w,det,label))
        means=np.stack([matrix[:,rng.integers(len(ids),size=len(ids))].mean(1) for _ in range(REPS)],axis=1)
        value=operation(matrix.mean(1));b=operation(means)
        bootraw[label]=b
        out[label]=dict(n=len(ids),value=float(value),ci=interval(b))
        return out[label]
    for c,k,v in cols:
        if v=="raw":pair(c+"_"+k,[(c,k)],lambda x:x[0])
    off=("OFF","C1");on=("ON100","C1")
    d=pair("D",[off,on],lambda x:x[0]-x[1])
    for k in (2,3,4):
        src=("ON100",f"C{k}")
        pair(f"delta{k}",[src,on],lambda x:x[0]-x[1])
        denom=pair(f"D_for_R{k}",[off,on,src],lambda x:x[0]-x[1])
        if d and d["ci"][0]*d["ci"][1]>0 and denom and denom["ci"][0]*denom["ci"][1]>0:
            pair(f"R{k}",[off,on,src],lambda x:(x[2]-x[1])/(x[0]-x[1]))
    for a,b in [(2,3),(2,4),(4,3)]:
        pair(f"delta{a}-delta{b}",[("ON100",f"C{a}"),("ON100",f"C{b}")],lambda x:x[0]-x[1])
    if "R2" in out and "R3" in out:
        pair("R2-R3",[off,on,("ON100","C2"),("ON100","C3")],lambda x:(x[2]-x[3])/(x[0]-x[1]))
    pair("C2_ON_minus_C1_OFF",[("ON100","C2"),off],lambda x:x[0]-x[1])
    for c in ("OFF","ON100","ON50","ON25"):
        pair(c+"_prompt",[(c,"C1"),(c,"C0")],lambda x:x[0]-x[1])
    cells=[("ON100","C2"),("ON100","C4"),("ON100-B","C2"),("ON100-B","C4")]
    pair("M",cells,lambda x:(x[0]+x[2]-x[1]-x[3])/2)
    for i,key in enumerate(("AA","AB","BB","BA")):pair(key,cells,lambda x:x[i])
    groups=["ON25","ON50","ON100"]
    dose={}
    for k in ("C1","C2"):
        ids=set.intersection(*(set(cols.get((c,k,"raw"),{})) for c in groups))
        for c in groups:
            if ids:
                dose.setdefault(c,{})[k]=dict(n=len(ids),mean_length=np.mean([lengths[c,q] for q in ids]),
                                               score=np.mean([cols[c,k,"raw"][q] for q in ids]))
    prompt_tpr = {}
    for c in ("OFF", "ON100", "ON100-B", "ON50", "ON25"):
        views = [{"answer": cols.get((c,k,"clean"),{}),
                  "calibration": cols.get(("calibration",k,"clean"),{})} for k in ("C0","C1")]
        if not all(set(views[0][field]) & set(views[1][field]) for field in ("answer","calibration")):
            continue
        ids, point, draws = boot(views, ["answer"], [ds,w,det,c,"clean-C0-C1"])
        draws = draws[:, :, 0]
        bootraw[c+"_clean_TPR"] = draws
        prompt_tpr[c] = dict(n_common=len(ids),C0=point[0,0],C1=point[1,0],
                             C0_ci=interval(draws[:,0]),C1_ci=interval(draws[:,1]),
                             delta=point[1,0]-point[0,0],delta_ci=interval(draws[:,1]-draws[:,0]))
    for k in ("C0","C1"):
        h=cols.get(("calibration",k,"clean"),{})
        if not h:continue
        threshold=np.quantile(list(h.values()),.99)
        ids=set.intersection(*(set(cols.get((c,k,"clean"),{})) for c in groups))
        for c in groups:
            if ids:
                entry=dose.setdefault(c,{})
                entry["tpr_"+k]=float(np.mean([cols[c,k,"clean"][q]>threshold for q in ids]))
                entry["tpr_mean_length"]=float(np.mean([lengths[c,q] for q in ids]))
                entry["tpr_n"]=len(ids)
    aux=None
    if det=="W1":
        dep=get_values(ds,w).get("D1",{});observed={}
        for f in (RUN/f"generations/test/{ds}/ON100").glob("*.jsonl"):
            for r in rows(f):observed[r["qid"]]=r
        vals=[];paired=[]
        for (q,k),lp in logp.items():
            if k!="C2" or (q,"C1") not in logp:continue
            # The normalization is the full answer window length, including its unscored first token.
            delta=float(np.sum(np.array(lp)-np.array(logp[q,"C1"]))/(len(lp)+1))
            vals.append(delta)
            if q in dep.get("ON100",{}) and q in dep.get("OFF",{}):
                ans=observed[q]["answer"]
                paired.append((delta,dep["ON100"][q]-dep["OFF"][q],len(ans.split()),repetition(ans,3)))
        if vals:
            aux=dict(n=len(vals),mean=np.mean(vals),quantiles=np.quantile(vals,[0,.1,.25,.5,.75,.9,1]).tolist())
            if len(paired)>3:
                arr=np.array(paired);rank=np.apply_along_axis(rankdata,0,arr)
                control=np.c_[np.ones(len(arr)),rank[:,2:]]
                residual=rank[:,:2]-control@np.linalg.lstsq(control,rank[:,:2],rcond=None)[0]
                aux.update(n_paired=len(arr),spearman=spearmanr(arr[:,0],arr[:,1]).statistic,
                           partial=np.corrcoef(residual.T)[0,1])
    (RUN/"bootstrap").mkdir(exist_ok=True);np.savez_compressed(RUN/f"bootstrap/{det}-{ds}-{w}.npz",**bootraw)
    return dict(contrasts=out,dose=dose,prompt_tpr=prompt_tpr,aux=aux,raw_changed={k:sum(v) for k,v in changed.items()})


if __name__=="__main__":
    f=RUN/"report/metrics.json";report=json.loads(f.read_text());report["mechanism"]={}
    for path in sorted((RUN/"whitebox").glob("*/*/*")):
        det,ds,w=path.parts[-3:]
        report["mechanism"].setdefault(ds,{}).setdefault(w,{})[det]=summarize(ds,w,det)
    f.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2))
