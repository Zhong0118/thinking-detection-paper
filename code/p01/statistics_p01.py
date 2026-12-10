"""Paired W150/W300 gate with joint question and calibration resampling."""
import itertools
import json
from pathlib import Path
import numpy as np
from scipy.stats import beta
from sklearn.metrics import roc_auc_score

from generate import RUN, rows
from text_ops import seed_for

REPS=2000


def interval(draws):
    return np.quantile(draws,[.025,.975]).tolist()


def cp(k,n):
    if not n:return [None,None]
    return [float(beta.ppf(.025,k,n-k+1)) if k else 0.,float(beta.ppf(.975,k+1,n-k)) if k<n else 1.]


def aligned(values, conditions):
    keys=sorted(set.intersection(*(set(v[c]) for v in values for c in conditions)))
    return keys,np.array([[[v[c][q] for q in keys] for c in conditions] for v in values])


def boot(values,conditions,key):
    keys,ai=aligned(values,conditions)
    cal_ids,cal=aligned(values,["calibration"]);cal=cal[:,0,:]
    if not keys or not cal_ids: raise ValueError(f"Empty common pool: {key}")
    draws=np.empty((REPS,len(values),len(conditions)))
    rng=np.random.default_rng(seed_for("joint-bootstrap",*key))
    tau=np.quantile(cal,.99,axis=1)
    point=(ai>tau[:,None,None]).mean(-1)
    for b in range(REPS):
        ic=rng.integers(len(cal_ids),size=len(cal_ids));it=rng.integers(len(keys),size=len(keys))
        threshold=np.quantile(cal[:,ic],.99,axis=1)
        draws[b]=(ai[:,:,it]>threshold[:,None,None]).mean(-1)
    return keys,point,draws


def get_values(ds,w,domain=None):
    det={}
    for path in sorted((RUN/f"scores/main/{ds}").glob("*")):
        v={}
        for p in path.glob("*.jsonl"):
            for r in rows(p):
                if r["window"]==w and r["natural"] and (domain is None or r["domain"]==domain):
                    v.setdefault(r["condition"],{})[r["qid"]]=r["score"]
        if all(c in v for c in ("OFF","ON100","calibration")):
            v.setdefault("human_test",{})
            det[path.name]=v
    return det


def stats(ds,w,det,suffix=""):
    results={}; raw={}
    for d,v in det.items():
        human=np.array(list(v["calibration"].values()));t=float(np.quantile(human,.99))
        held=np.array(list(v["human_test"].values()));k=int((held>t).sum())
        stats={}
        for c,items in v.items():
            if c in ("calibration","human_test"):continue
            x=np.array(list(items.values()))
            auc=roc_auc_score([0]*len(human)+[1]*len(x),np.r_[human,x])
            stats[c]=dict(n=len(x),tpr=float((x>t).mean()),auc=float(auc))
        keys,pt,b=boot([v],["OFF","ON100"],[ds,w,d])
        diff=b[:,0,1]-b[:,0,0];raw[d]=b
        results[d]=dict(n_common=len(keys),off=pt[0,0],on=pt[0,1],off_ci=interval(b[:,0,0]),on_ci=interval(b[:,0,1]),
                        delta=pt[0,1]-pt[0,0],ci=interval(diff),threshold=t,human_n=len(held),fp=k,
                        fpr=k/len(held) if len(held) else None,fpr_ci=cp(k,len(held)),calibration_n=len(human),conditions=stats,
                        exposure="已知重叠" if (ds,d)==("RAID","S1") else "未知",
                        baseline="天花板" if stats["OFF"]["tpr"]>.95 else "地板" if stats["OFF"]["tpr"]<.15 else "")
    pairs={}
    for d,s in itertools.product([k for k in det if k.startswith("D")],[k for k in det if k.startswith("S")]):
        keys,p,b=boot([det[d],det[s]],["OFF","ON100"],[ds,w,d,s])
        difference=p[0]-p[1];draws=b[:,0,:]-b[:,1,:];raw[d+"-"+s]=b
        pairs[d+"-"+s]=dict(n=len(keys),diff=difference.tolist(),ci=[interval(draws[:,i]) for i in range(2)])
    out=RUN/"bootstrap";out.mkdir(exist_ok=True)
    np.savez_compressed(out/f"{ds}-{w}{suffix}.npz",**raw)
    return dict(detectors=results,pairs=pairs)


def decide(data,omit_overlap):
    desc=False;asc=False;path1=[];path2=[];robust=[]
    for ds,other in (("RAID","HC3"),("HC3","RAID")):
        v=data[ds]["W150"]["detectors"];o=data[other]["W150"]["detectors"]
        for d,r in v.items():
            if omit_overlap and r["exposure"]=="已知重叠":continue
            desc |= r["ci"][1]<0;asc |= r["ci"][0]>0
        both=[d for d in v.keys()&o.keys() if not(omit_overlap and "已知重叠" in (v[d]["exposure"],o[d]["exposure"]))]
        for a,b in itertools.combinations(sorted(both),2):
            if {a,b}=={"D1","D2"}:continue
            if all(v[k]["delta"]<=-.15+1e-12 and v[k]["ci"][1]<0 and o[k]["delta"]<0 for k in (a,b)):
                path1.append([ds,a,b])
                robust.append(all(data[x].get("W300",{}).get("detectors",{}).get(k,{}).get("delta",1)<0 for k in (a,b) for x in (ds,other)))
        for key,row in data[ds]["W150"]["pairs"].items():
            if not set(key.split("-")).issubset(both):continue
            diff=np.array(row["diff"]);other_diff=data[other]["W150"]["pairs"][key]["diff"]
            if diff.prod()<0 and min(abs(diff))>=.1-1e-12 and all(l*h>0 for l,h in row["ci"]) and all(diff*other_diff>0):
                path2.append([ds,key]);robust.append(all(np.all(np.asarray(data[x].get("W300",{}).get("pairs",{}).get(key,{"diff":[0,0]})["diff"])*diff>0) for x in (ds,other)))
    return dict(G1="否决" if not desc and asc else "通过",path1=path1,path2=path2,
                W300=all(robust) if robust and all("W300" in data[x] for x in data) else None)


if __name__=="__main__":
    data={}
    for ds in ("RAID","HC3"):
        data[ds]={}
        for w in ("W150","W300","full"):
            dscores=get_values(ds,w)
            if dscores:data[ds][w]=stats(ds,w,dscores)
    trace_data={}
    for ds,windows in data.items():
        flagged={c:{r["qid"] for r in rows(RUN/f"splits/{ds}-{c}-holes.jsonl") if r["W150"]}
                 for c in ("calibration","human_test")}
        trace_data[ds]={}
        for w in windows.keys() & {"W150","W300"}:
            det=get_values(ds,w)
            for v in det.values():
                for c,ids in flagged.items():
                    v[c]={q:score for q,score in v[c].items() if q not in ids}
            trace_data[ds][w]=stats(ds,w,det,"-hole-filtered")
    trace_gate=decide(trace_data,False)
    per_domain=[]
    for w in data["RAID"]:
        for domain in ("news","books","wiki"):
            if domain=="wiki" and w=="W300":
                n=sum(r["domain"]==domain and r[w] is not None for r in rows(RUN/"splits/RAID-calibration-holes.jsonl"))
                for det in data["RAID"][w]["detectors"]:
                    per_domain.append(dict(domain=domain,window=w,detector=det,n=n,status=f"人写不足（n={n}）"))
                continue
            for det,values in get_values("RAID",w,domain).items():
                threshold=np.quantile(list(values["calibration"].values()),.99)
                for c,scores in values.items():
                    if c=="calibration" or not scores:continue
                    per_domain.append(dict(domain=domain,window=w,detector=det,condition=c,n=len(scores),
                                           threshold=float(threshold),positive_rate=float(np.mean(np.array(list(scores.values()))>threshold))))
    full=decide(data,False);sensitivity=decide(data,True)
    def signs(r):return (r["G1"],bool(r["path1"]),bool(r["path2"]),r["W300"])
    (RUN/"report/metrics.json").write_text(json.dumps(dict(deployment=data,raid_domain_thresholds=per_domain,gate=full,without_overlap=sensitivity,
           trace_filtered=trace_data,trace_gate=trace_gate,trace_consistent=signs(full)==signs(trace_gate),exposure_consistent=signs(full)==signs(sensitivity)),ensure_ascii=False,indent=2,allow_nan=False))
