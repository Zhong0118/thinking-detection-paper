"""F8/F10/F12. One common OFF-chat baseline per existing answer. No generation."""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from collections import Counter
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np

RID = "A2_20261211T165300Z"
LOCK = "8e9f2cda9a0efc73a26dbbf7ad7d56f1648b57bf229e6641c65f0f3f0b733bd7"
TRUE_SHA = "d773aac056275598a84882a97c76e318a22cbb8eab0d82a425addbdf13d15246"
CALL_SHA = "4e9c57fe0b083520d8d0cb43de4e628597110511fa98f6990414f886bad0b51a"
EFFECT_SHA = "48b681f0c2996e3c5896b7b09e3f641a44557c41d1f4b4ec06416f66d295b26e"
ALGS = ("lapd", "fast", "w1")
ARMS = ("think", "plan")
SCOPES = ("all", "RAID", "HC3")
METRICS = ("O", "B", "X", "O_minus_B", "B_minus_X", "M")
FEATURES = ("prefix_tokens", "own_3gram", "retained_fraction", "prefix_pair_lexical_distance")
EXPORTS = ("f8_decomposition.csv", "f10_prefix.csv", "f12_association.csv", "mechanism_checks.json")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def table(path, expected):
    data = path.read_bytes()
    lf = data.replace(b"\r\n", b"\n")
    check(any(sha256(x).hexdigest() == expected for x in (data, lf, lf.replace(b"\n", b"\r\n"))),
          "Historical CSV changed: " + path.name)
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def bit(text):
    check(text in ("True", "False"), "Unknown Boolean in archived table")
    return text == "True"


def index_calls(rows):
    result = {}
    for x in rows:
        if x["window"] != "W150" or not x["qid"]:
            continue
        key = x["dataset"], x["domain"], x["qid"]
        check(key not in result, "Duplicate historical W3 call")
        result[key] = [int(not bit(x[name])) for name in ("A_C0", "B_C0")]
    return result


def check_true(records, old, e):
    true = [r for r in old if r["kind"] == "think"]
    ref = {(r["dataset"],r["domain"],r["qid"],bit(r["masked"]),r["alg"]):float(r["M"]) for r in true}
    check(len(ref) == len(true) == len(records)*6, "Historical true M count drift")
    errors = []
    for r in records:
        for masked in (False, True):
            v = e.effects(r, "think", masked)
            for alg, y in zip(ALGS, v, strict=True):
                errors.append(abs(float(y) - ref[r["dataset"],r["domain"],r["qid"],masked,alg]))
    check(np.all(np.isfinite(errors)) and max(errors) < 1e-8, "P01d true M no longer matches E")
    return max(errors)


def check_m_summary(records, published, e):
    # Check paired point estimates against the public E export before any new forward.
    errors = []
    for row in published:
        if row["pool"] != "paired":
            continue
        ds, masked, alg = row["dataset"], bit(row["masked"]), row["algorithm"]
        use = [r for r in records if ds in ("all",r["dataset"])]
        check(len(use) == int(row["n"]), "E paired sample size drift")
        means = {k:np.mean([e.effects(r,k,masked)[ALGS.index(alg)] for r in use]) for k in ARMS}
        means["think_minus_plan"] = means["think"] - means["plan"]
        errors.append(float(abs(means[row["metric"]] - float(row["mean"]))))
    check(len(errors) == 54 and np.all(np.isfinite(errors)) and max(errors) < 1e-8, "E M summary drift")
    return max(errors)


def shared(scores, masked, kind, j, active, seed, digest):
    # O and X must use the same target positions as B.
    pair = [s for s in scores if s["kind"] == kind and s["answer"] == j and s["masked"] is masked]
    check(len(pair) == 2 and {s["prefix"] for s in pair} == {0,1}, "Invalid E answer cells")
    for s in pair:
        check(s["seed"] == seed and s["mask_hash"] == digest(active.tolist()) and
              s["retained"] == int(active.sum()) > 0, "Target/seed/mask mismatch")
    cells = {s["prefix"]:np.asarray([s[k] for k in ALGS],float) for s in pair}
    return cells[j], cells[1-j]


def baseline(pair, prefix, ids, keep, seed):
    import torch
    ref, sc, y = pair.forward(prefix, ids)
    check(ref.shape == sc.shape and y.shape == (1,len(keep)) and
          y[0].tolist() == ids[1:], "B target sequence differs")
    output = []
    for active in (np.ones_like(keep), keep):
        idx = torch.as_tensor(active,device=y.device)
        u,v,l = ref[:,idx],sc[:,idx],y[:,idx]
        stats = pair.stats(u,v,l,seed)
        stats["w1"] = pair.stat(v,v,l)
        output.append([float(stats[k]) for k in ALGS])
        del u,v,l
    check(np.isfinite(output).all(), "Invalid B score")
    return output


def decomposition(o,b,x):
    check(o.shape == b.shape == x.shape and np.isfinite([o,b,x]).all(), "Invalid score block")
    return np.stack([o,b,x,o-b,b-x,o-x],axis=-1)


def distance(a,b):
    # Pairwise lexical diversity of two plans or two traces. Content and punctuation differ.
    def words(text):
        return set(re.findall(r"\w+",text.casefold()))
    u,v = words(a),words(b)
    check(u and v, "Empty lexical representation")
    return 1-len(u&v)/len(u|v)


def compute_one(row, record, orig, src, pair, work, e):
    from text_ops import seed_for
    from generate import chat
    q = row["qid"]
    prefix = list(chat(pair.tok,row["user"],False))
    check(prefix == list(pair.prefix("P3b",row["user"])), "Common B template drift")
    data = list(e.pairs(row,"formal",src,pair.tok,orig))
    check(len(data) == 4 and len(record["scores"]) == 16 and not record["failures"], "Missing M4 inputs")
    check(e.digest([z[0] for z in data]) == e.digest(record["audits"]), "Reconstructed E audit drift")
    # Axes: arm, answer, mask, algorithm.
    o,b,x = [np.empty((2,2,2,3),float) for _ in range(3)]
    feats = []
    forwards = 0
    for i,kind in enumerate(ARMS):
        samples = [z for z in data if z[0]["kind"] == kind]
        check([t[0]["sample"] for t in samples] == [0,1], "Sample order drift")
        feats.append([*(float(np.mean([d[0][name] for d in samples]))
                        for name in ("prefix_tokens","own3","fraction")),distance(samples[0][4],samples[1][4])])
        for info,contexts,ids,keep,_ in samples:
            j = info["sample"]
            if kind == "plan":
                rendered = list(chat(pair.tok,row["user"]+"\n\nUse this writing outline:\n"+samples[j][4],False))
                check(rendered == contexts[j]["answer_context_ids"], "Outline context drift")
            seed = seed_for("p01d-M4",q,j)
            masks = (np.ones_like(keep),keep)
            for m,active in enumerate(masks):
                o[i,j,m],x[i,j,m] = shared(record["scores"],bool(m),kind,j,active,seed,e.digest)
            key = [LOCK,q,kind,j,seed,e.digest([prefix,ids,keep.tolist()]),e.digest(record)]
            path = work/"baseline"/f"{q}-{kind}-{j}.json"
            def make():
                nonlocal forwards
                forwards += 1
                return baseline(pair,prefix,ids,keep,seed)
            scores = np.asarray(e.cached(path,key,make),float)
            check(scores.shape == (2,3), "Unexpected baseline shape")
            b[i,j] = scores
    y = decomposition(o,b,x)
    for i,kind in enumerate(ARMS):
        for m in range(2):
            check(np.allclose(y[i,:,m,:,-1].mean(axis=0),e.effects(record,kind,bool(m)),atol=1e-9,rtol=0),
                  "Within-topic M differs from E")
    return y, np.asarray(feats), forwards


def resample(labels, reps, seed):
    rng = np.random.default_rng(seed)
    groups = [[i for i,k in enumerate(labels) if k == tag] for tag in sorted(set(labels))]
    check(groups and all(len(g)>1 for g in groups), "Insufficient stratum for bootstrap")
    return np.concatenate([rng.choice(g,(reps,len(g)),replace=True) for g in groups],axis=1)


def paired_rows(y, labels, reps, seed, ds):
    # Collapse both answers before averaging over questions. Reuse draws across every contrast.
    a = y.mean(axis=2)  # n, arm, mask, algorithm, metric
    arms = np.concatenate([a,a[:,0:1]-a[:,1:2]],axis=1)
    arr = np.concatenate([arms,arms[:,:,1:2]-arms[:,:,0:1]],axis=2)
    idx = resample(labels,reps,seed)
    point = arr.mean(axis=0)
    draws = np.concatenate([arr[i].mean(axis=1) for i in np.array_split(idx,max(1,reps//128))])
    low,high = np.quantile(draws,[.025,.975],axis=0)
    rows = []
    for i,arm in enumerate((*ARMS,"think_minus_plan")):
        for j,mask in enumerate(("bare","masked","masked_minus_bare")):
            for k,alg in enumerate(ALGS):
                for t,metric in enumerate(METRICS):
                    key = (i,j,k,t)
                    rows.append(dict(dataset=ds,n=len(y),arm=arm,mask=mask,algorithm=alg,metric=metric,
                                     mean=point[key],lo=low[key],hi=high[key],reps=reps,status="exploratory"))
    return rows


def ranks_rho(x,y):
    from scipy.stats import rankdata
    u,v = (rankdata(a,axis=-1) for a in (x,y))
    u -= u.mean(axis=-1,keepdims=True)
    v -= v.mean(axis=-1,keepdims=True)
    den = np.sqrt(np.sum(u*u,axis=-1)*np.sum(v*v,axis=-1))
    return np.divide(np.sum(u*v,axis=-1),den,out=np.full_like(den,np.nan),where=den>0)


def diagnostics(y,features,ds):
    # Descriptive only; average the two predictors per topic before ranking.
    yy = y.mean(axis=2)[:,:,1]  # masked
    rows = []
    for arm, a, x in (("think",yy[:,0],features[:,0]),("plan",yy[:,1],features[:,1]),
                      ("think_minus_plan",yy[:,0]-yy[:,1],features[:,0]-features[:,1])):
        for j,feature in enumerate(FEATURES):
            q25,med,q75 = np.quantile(x[:,j],[.25,.5,.75])
            for k,alg in enumerate(ALGS):
                for t in (3,4,5):
                    rho = float(ranks_rho(x[:,j],a[:,k,t]))
                    rows.append(dict(dataset=ds,n=len(y),arm=arm,mask="masked",feature=feature,q25=q25,
                                     median=med,q75=q75,algorithm=alg,metric=METRICS[t],
                                     spearman=rho if np.isfinite(rho) else None,
                                     status="descriptive" if np.isfinite(rho) else "constant"))
    return rows


def associations(y,keys,calls,ds,reps,seed):
    # W3 uses clean W150, C0 and its own RNG. No B or O value is reused as the outcome.
    indices = [i for i,k in enumerate(keys) if k in calls]
    n = len(indices)
    header = dict(dataset=ds,eligible=len(keys),n=n,unmatched=len(keys)-n)
    if n < 3:
        return [dict(**header,status="insufficient_W3_overlap")]
    missed = np.array([calls[keys[i]] for i in indices])
    strata = [keys[i][:2] for i in indices]
    idx = resample(strata,reps,seed) if min(Counter(strata).values()) >= 2 else None
    rows = []
    for m in (0,1):
        data = y[indices,0,:,m,0,:]  # think only, LAPD only
        comparisons = [("A_gain_vs_B_miss",data[:,0,3],missed[:,1]),
                       ("B_gain_vs_A_miss",data[:,1,3],missed[:,0])]
        for j in (3,4,5):
            comparisons.append((METRICS[j]+"_vs_miss_count",data[:,:,j].mean(axis=1),missed.sum(axis=1)))
        for name,x,z in comparisons:
            rho = float(ranks_rho(x,z))
            rhos = ranks_rho(x[idx],z[idx]) if idx is not None else np.array([])
            valid = rhos[np.isfinite(rhos)]
            ok = np.isfinite(rho) and len(valid)>=.95*reps
            lo,hi = np.quantile(valid,[.025,.975]) if ok else (None,None)
            rows.append(dict(**header,algorithm="lapd",arm="think",mask="masked" if m else "bare",contrast=name,
                             spearman=rho if np.isfinite(rho) else None,lo=lo,hi=hi,valid_reps=len(valid),
                             requested_reps=reps,status="exploratory_fixed_calls" if ok else "insufficient_variation"))
    return rows


def run(a):
    import m4_repair as e
    check(e.ALGS == ALGS and e.ARMS == ARMS, "P01e arm or algorithm drift")
    e_root = a.base/"runs/P01e_A_v2"/RID
    old = a.base/"runs/P01d/report"
    src = SimpleNamespace(work=e_root/"private/m4",lock=LOCK)
    manifest = json.loads((src.work/"manifest.json").read_text())
    check(e.digest(manifest) == LOCK, "Unexpected E run")
    warm,formal = e.splits(a.base)
    orig = e.original(a.base,formal)
    check(manifest["formal"] == e.digest(formal) and manifest["warm"] == e.digest(warm)
          and manifest["raw_source"] == e.digest([orig[k] for k in sorted(orig)]), "Historical input drift")
    keys = [(row["dataset"],row["domain"],row["qid"]) for row in formal]
    # None as pair and engine disables the E cache writer, even when a record is missing.
    records = [e.question_cache(src,row,orig,None) for row in formal]
    check(keys == [(r["dataset"],r["domain"],r["qid"]) for r in records], "M4 key mismatch")
    check(len(records) == 60 and all(len(r["scores"]) == 16 for r in records), "960 E score rows required")
    true_error = check_true(records,table(old/"m4_question_level.csv",TRUE_SHA),e)
    public = e_root/"report/m4-summary/m4_effects.csv"
    if not public.exists():
        public = e_root/"export_full_1eb22756e0f84384/m4-summary/m4_effects.csv"
    summary_error = check_m_summary(records,table(public,EFFECT_SHA),e)
    src_calls = old/"m1_w3_prompt_stability.csv"
    calls = index_calls(table(src_calls,CALL_SHA)) if src_calls.is_file() else {}
    spec = dict(mechanism_sha256=e.hashfile(Path(__file__)),src=LOCK,scores=e.digest(records),
                seed=a.seed,reps=a.reps,w3_sha256=CALL_SHA if calls else None)
    e.freeze(a.work/"inputs.json",spec)
    import torch
    from m2_templates import Pair
    check(os.environ.get("CUDA_VISIBLE_DEVICES") and torch.cuda.device_count() == 2, "Reserve two visible GPUs")
    pair = Pair("Q")
    check(pair.tok.get_vocab() == pair.bt.get_vocab(), "Tokenizer vocabulary drift")
    ys,features,forwards = [],[],0
    start = time.monotonic()
    with torch.inference_mode():
        for i,(r,record) in enumerate(zip(formal,records,strict=True),1):
            y,f,n = compute_one(r,record,orig,src,pair,a.work,e)
            ys.append(y)
            features.append(f)
            forwards += n
            if i == 1 or i % 10 == 0:
                print(f"F8 {i}/60 topics. New paired forwards this invocation: {forwards}",flush=True)
    y = np.stack(ys)
    features = np.stack(features)
    check(y.shape == (60,2,2,2,3,6) and np.isfinite(features).all(), "Unexpected paired shape")
    residual = float(np.max(np.abs(y[...,3]+y[...,4]-y[...,5])))
    check(residual<1e-9,"Decomposition failed")
    results,diagnostic,assoc = [],[],[]
    for ds in SCOPES:
        ix = [i for i,key in enumerate(keys) if ds in (key[0],"all")]
        group = [keys[i] for i in ix]
        results += paired_rows(y[ix],[k[:2] for k in group],a.reps,a.seed,ds)
        diagnostic += diagnostics(y[ix],features[ix],ds)
        assoc += associations(y[ix],group,calls,ds,a.reps,a.seed)
    for filename,rows in zip(EXPORTS[:3],(results,diagnostic,assoc),strict=True):
        e.csvout(a.out/filename,rows)
    report = dict(**spec,n_questions=len(ys),n_E_scores=sum(len(r["scores"]) for r in records),
                  true_M_checks=len(records)*6,true_M_max_abs_error=true_error,
                  E_summary_checks=54,E_summary_max_abs_error=summary_error,
                  max_decomposition_error=residual,baseline_pairs_total=len(ys)*4,
                  new_forward_pairs_this_invocation=forwards,cache_hits=len(ys)*4-forwards,
                  baseline_masked_and_bare=len(ys)*8,n_W3_matched=sum(k in calls for k in keys),
                  F12_status="available" if calls else "missing_W3_table",
                  elapsed_after_model_load_s=time.monotonic()-start,
                  peak_allocated_MiB=[torch.cuda.max_memory_allocated(i)/2**20 for i in range(2)])
    e.atomic(a.out/EXPORTS[3],e.encode(report))


def main():
    import fcntl
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("base","out","work"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--reps",type=int,default=5000)
    p.add_argument("--seed",type=int,default=20261212)
    a = p.parse_args()
    a.base,a.out,a.work = a.base.resolve(),a.out.resolve(),a.work.resolve()
    check(a.reps>=1000 and a.seed>=0, "Invalid bootstrap configuration")
    os.umask(0o077)
    os.environ["BASE_DIR"] = str(a.base)
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    for path in (a.work,a.out):
        parts = path.relative_to(a.base/"runs").parts
        check(len(parts)>=3 and parts[0].startswith("P01f"), "Require isolated P01f outputs")
    check(not a.out.is_relative_to(a.work) and not a.work.is_relative_to(a.out), "Public/private overlap")
    for path in (a.work,a.out):
        path.mkdir(exist_ok=True,parents=True)
    with (a.work/"mechanism.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(a)


if __name__ == "__main__":
    main()
