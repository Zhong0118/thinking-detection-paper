"""Isolated P01e protocol comparison. Only the warm review file is edited by the auditor."""
import argparse
import csv
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
import re
import sys
import time
import numpy as np

CODE = Path(__file__).resolve().parents[1]
MODES = ("ON100", "ON100-B")
ARMS = ("think", "plan")
ALGS = ("lapd", "fast", "w1")
SPLITS = {"RAID": "313f5be3904e63e59726d3ed91d8fd34993ee0c6b3e513faa01ba170980e702f",
          "HC3": "c9278ed2a0b43f540c20fe5d0bd4f969d4c20b3aef51a24a6d31d03c8599ef48"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False)


def digest(obj):
    return sha256(encode(obj).encode()).hexdigest()


def hashfile(path):
    with path.open("rb") as stream:
        h = sha256()
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def atomic(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def freeze(path, obj):
    if path.exists():
        require(json.loads(path.read_text()) == obj, f"Changed inputs or cache: {path}. Use a fresh work directory.")
    else:
        atomic(path, encode(obj))


def cached(path, key, produce=None):
    if path.exists():
        item = json.loads(path.read_text())
        require(item["key"] == key and digest(item["data"]) == item["sha256"], f"Invalid cache {path}")
        return item["data"]
    if produce is None:
        raise FileNotFoundError(path)
    data = produce()
    atomic(path, encode(dict(key=key, data=data, sha256=digest(data))))
    return data


def csvout(path, rows):
    fh = io.StringIO()
    w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    w.writeheader()
    w.writerows(rows)
    atomic(path, fh.getvalue())


def plan_prompt(user, suffix, target):
    tail = "\n\n" + suffix
    require(user.endswith(tail) and user.count(suffix) == 1, "Unexpected or duplicate SUFFIX")
    task = user[:-len(tail)].strip()
    require(task and "<|" not in task, "Invalid assignment")
    # Quoted writing task is data. Keep the actual output instruction last.
    return ("You are planning a future piece of writing. The following JSON string describes "
            "the future assignment. Do not execute the assignment now.\n" + json.dumps(task, ensure_ascii=False)
            + "\nReturn ONLY an ordinary writing outline for that assignment. "
            "Use bullet lines beginning with '- ' for paragraph goals, key facts or examples. "
            "Use short note fragments. No draft, full prose, reasoning transcript or explanation. "
            f"Aim for about {max(80, min(300, target))} words in total.")


def structured(text):
    return len(re.findall(r"(?m)^\s*(?:[-*•]|\d+[.)])\s+\S", text)) >= 3


def objective(rows):
    overlap = [r["own5"] for r in rows if r["own5"] is not None]
    good = sum(r["body_natural"] and r["fraction"] >= .5 for r in rows)
    info = dict(n=len(rows), structured=sum(r["structured"] for r in rows),
                valid_plans=sum(r["prefix_natural"] for r in rows),
                leaked=sum(r["leak"] for r in rows), natural_W150_half_kept=good,
                median_own5=float(np.median(overlap)) if overlap else None, max_own5=max(overlap, default=None))
    info["pass_numeric"] = bool(info["n"] == info["structured"] == info["valid_plans"] == 24
                                and info["leaked"] == 0 and good >= 22 and len(overlap) >= 22
                                and info["median_own5"] <= .2 and info["max_own5"] < .8)
    return info


def review_ok(template, review):
    if review.get("blind_sha256") != template["blind_sha256"]:
        return False
    verdict = review.get("reviews", {})
    return set(verdict) == set(template["reviews"]) and len(verdict) == 24 and all(
        r.get("is_outline") is True and r.get("is_draft") is False and r.get("copied") is False
        and isinstance(r.get("note"), str) and r["note"].strip() for r in verdict.values())


def splits(base):
    warm, formal = [], []
    for ds, expected in SPLITS.items():
        path = base / f"runs/P01d/splits/{ds}-S30.jsonl"
        require(hashfile(path) == expected, f"Frozen S30 mismatch: {ds}")
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        require(len(rows) == 30, ds)
        formal.extend(rows)
        other = [json.loads(s) for s in (base / f"runs/P01/splits/{ds}-warm.jsonl").read_text().splitlines()]
        chosen = []
        for domain in sorted({r["domain"] for r in rows}):
            pool = sorted((r for r in other if r["domain"] == domain), key=lambda x: digest(x["qid"]))
            chosen.extend(pool[:2 if ds == "RAID" else 6])
        require(len(chosen) == 6 and all(r["dataset"] == ds for r in chosen), ds)
        warm.extend(chosen)
    require(len({r["qid"] for r in warm + formal}) == 72, "Overlapping question ids")
    key = lambda r: (r["domain"], r["title"])
    require(not set(map(key, warm)).intersection(map(key, formal)), "Overlapping titles")
    return warm, formal


def original(base, formal):
    result = {}
    for ds in SPLITS:
        wanted = {r["qid"] for r in formal if r["dataset"] == ds}
        for mode in MODES:
            for path in sorted((base / f"runs/P01/generations/test/{ds}/{mode}").glob("*.jsonl")):
                for line in path.read_text().splitlines():
                    x = json.loads(line)
                    k = x["qid"], mode
                    if x["qid"] in wanted:
                        require(k not in result and x["condition"] == mode and x["dataset"] == ds, str(k))
                        result[k] = x
    require(len(result) == 120, "Missing original ON100/ON100-B records")
    return result


def fingerprint(a, warm, formal, orig):
    # Version lock. Full weight hash on first use, then check filesystem signature and recorded hash.
    paths = [CODE / f for f in ("p01/generate.py", "p01/whitebox.py", "p01/deploy.py", "p01/text_ops.py",
                               "p01d/common.py", "p01d/m4_outline.py", "p01d/m2_templates.py", "p01d/m3a_gen_smollm3.py")]
    paths += [Path(__file__).resolve(), a.base / "third_party/fast-detect-gpt/scripts/fast_detect_gpt.py"]
    lapd = sorted((a.base / "third_party/LAPD/method").rglob("*.py"))
    require(lapd, "Missing local LAPD implementation")
    paths.extend(lapd)
    for name in ("Qwen3-8B", "Qwen3-8B-Base"):
        folder = a.base / "models/p01" / name
        weights = sorted(folder.glob("*.safetensors"))
        require(weights, f"Missing {name} safetensors")
        paths.extend(weights)
        paths.extend(p for p in sorted(folder.iterdir()) if p.suffix in (".json", ".jinja", ".txt", ".model"))
    manifest = a.work / "manifest.json"
    previous = json.loads(manifest.read_text())["inputs"] if manifest.exists() else {}
    inputs = {}
    for p in paths:
        st = p.stat()
        sig = [str(p.resolve()), st.st_size, st.st_mtime_ns, st.st_ctime_ns]
        prior = previous.get(str(p), {})
        old = p.suffix == ".safetensors" and sig == prior.get("signature")
        inputs[str(p)] = dict(signature=sig if p.suffix == ".safetensors" else [],
                              sha256=prior["sha256"] if old else hashfile(p))
    lock = dict(inputs=inputs, warm=digest(warm), formal=digest(formal),
                raw_source=digest([orig[k] for k in sorted(orig)]),
                versions={pkg: version(pkg) for pkg in ["torch", "numpy", "transformers"]})
    freeze(manifest, lock)
    return digest(lock)


def produce_pair(row, arm, phase, a, engine, tok, eos, orig):
    from generate import chat, decode
    from text_ops import SUFFIX, seed_for
    q = row["qid"]
    def build():
        if arm == "plan":
            sizes = [180, 300] if phase == "warm" else [
                len(decode(tok, orig[q, mode]["think_ids"]).split()) for mode in MODES]
            prompts = [plan_prompt(row["user"], SUFFIX, n) for n in sizes]
            limit = 1024
        else:
            plans = produce_pair(row, "plan", phase, a, None, tok, eos, orig)
            prompts = [row["user"] + "\n\nUse this writing outline:\n" + p["answer"] for p in plans]
            limit = 1024
        ps = [list(chat(tok, s, False)) for s in prompts]
        seeds = [seed_for("P01e-M4", phase, arm, q, mode) for mode in MODES]
        require(len(set(seeds)) == 2, "Seed collision")
        records = []
        for seed, ctx, prompt, (ids, reason) in zip(seeds, ps, prompts, engine.batch(ps, seeds, limit), strict=True):
            ids = list(ids)
            if ids and ids[-1] in eos:
                ids.pop()
            records.append(dict(qid=q, answer_context_ids=ctx, answer_ids=ids, answer=decode(tok, ids),
                                natural=reason == "stop", finish_reason=reason, seed=seed, prompt_hash=digest(prompt)))
        return records
    path = a.work / phase / arm / f"{q}.json"
    key = [a.lock, phase, arm, q]
    if arm == "body":
        key.append(hashfile(a.work / phase / "plan" / f"{q}.json"))
    return cached(path, key, build if engine is not None else None)


def pairs(row, phase, a, tok, orig):
    from generate import decode, chat
    from whitebox import raw_window
    from m4_outline import overlap
    q = row["qid"]
    plans, bodies = [produce_pair(row, arm, phase, a, None, tok, None, orig) for arm in ("plan", "body")]
    for kind in (("plan",) if phase == "warm" else ARMS):
        if kind == "think":
            z = [orig[q, mode] for mode in MODES]
            for x in z:
                require(x["chat_ids"] == list(chat(tok, row["user"], True)), f"P01 context drift {q}")
                joined=x["answer_context_ids"]+x["answer_ids"]
                emitted=x["chat_ids"]+x["generated_ids"]
                require(joined==emitted or (x["natural"] and joined==emitted[:-1]),"P01 context/body misalignment")
                require(x["answer_context_ids"][:len(x["chat_ids"])]==x["chat_ids"],"Missing task")
                require(decode(tok,x["think_ids"]).strip(),"Blank historical trace")
            prefix_ids = [x["think_ids"] for x in z]
            prefix_ok = [x["natural"] for x in z]
        else:
            z = bodies
            prefix_ids = [x["answer_ids"] for x in plans]
            prefix_ok = [x["natural"] for x in plans]
        texts = [decode(tok, ids) for ids in prefix_ids]
        for j, x in enumerate(z):
            ids = raw_window(tok, x, 150)
            has_window = ids is not None and len(ids) > 1
            keep, rates = overlap(tok, ids, *texts) if has_window else (np.zeros(0, bool), {})
            if has_window:
                require(len(keep) == len(ids)-1, "Incorrect answer mask length")
            leak = any(tag in texts[j] + x["answer"] for tag in ("<think>", "</think>", "<|im_start|>", "<|im_end|>"))
            rowinfo = dict(dataset=row["dataset"], domain=row["domain"], kind=kind, sample=j,
                           prefix_tokens=len(prefix_ids[j]), context_tokens=len(x["answer_context_ids"]),
                           prefix_natural=prefix_ok[j], body_natural=x["natural"], nonempty=bool(texts[j].strip()),
                           structured=structured(texts[j]), leak=leak, W150=has_window,
                           targets=len(keep), kept=int(sum(keep)), fraction=float(sum(keep)/max(1, len(keep))),
                           **{f"own{n}": rates.get(f"prefix{j}_{n}gram") for n in (1, 3, 5)})
            yield rowinfo, z, ids, keep, texts[j]


def generate(a, group, phase, orig):
    import torch
    from generate import Engine, MODEL
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    eos = json.loads((MODEL / "generation_config.json").read_text())["eos_token_id"]
    if isinstance(eos, int):
        eos = [eos]
    engine = Engine("transformers", 12288, eos)
    if engine.model.generation_config.pad_token_id is None:
        engine.model.generation_config.pad_token_id = eos[0]
    require(next(engine.model.parameters()).dtype == torch.bfloat16, "Generation dtype drift")
    rows, blind = [], []
    for row in group:
        for step in ("plan", "body"):
            produce_pair(row, step, phase, a, engine, tok, eos, orig)
        for info, z, _, _, text in pairs(row, phase, a, tok, orig):
            rows.append(info)
            if phase == "warm":
                blind.append(dict(id=digest([a.lock, row["qid"], info["sample"]])[:16],
                                  plan=text, body=z[info["sample"]]["answer"]))
    if phase == "warm":
        content = "".join(encode(x)+"\n" for x in sorted(blind, key=lambda r:r["id"]))
        blind_path = a.work / "warm_blind.jsonl"
        atomic(blind_path, content)
        template = dict(blind_sha256=hashfile(blind_path), reviews={
            x["id"]: dict(is_outline=None, is_draft=None, copied=None, note="") for x in blind})
        freeze(a.work / "warm_review.template.json", template)
        gate = objective(rows)
        freeze(a.work / "warm_gate.json", dict(gate=gate, template_hash=digest(template), manifest=a.lock))
        atomic(a.out / "m4_warm.json", encode(gate))
        require(gate["pass_numeric"], "Failed warm output quality. No formal run.")
    else:
        quality(rows, a.out / "m4_formal_quality.csv")


def validate_review(a):
    gate = json.loads((a.work / "warm_gate.json").read_text())
    template = json.loads((a.work / "warm_review.template.json").read_text())
    review = json.loads((a.work / "warm_review.json").read_text())
    require(gate["gate"]["pass_numeric"] and gate["manifest"] == a.lock and
            gate["template_hash"] == digest(template) and template["blind_sha256"] == hashfile(a.work / "warm_blind.jsonl")
            and review_ok(template, review), "Warm review incomplete or failed. Formal generation disabled.")
    freeze(a.work / "warm_review.lock.json", dict(sha256=digest(review)))
    atomic(a.out / "m4_warm_review.json", encode(dict(passed=24, review_hash=digest(review))))


def quality(rows, path):
    out = []
    for ds in ("RAID", "HC3", "all"):
        for kind in ARMS:
            for sample in (0, 1):
                v = [r for r in rows if r["kind"] == kind and r["sample"] == sample and ds in ("all", r["dataset"])]
                item = dict(dataset=ds, kind=kind, sample=sample, n=len(v))
                for k in ("prefix_natural", "body_natural", "nonempty", "leak", "structured", "W150"):
                    item[k] = sum(r[k] for r in v)
                item["empty_mask"] = sum(r["W150"] and not r["kept"] for r in v)
                for key in ("prefix_tokens", "context_tokens", "own1", "own3", "own5", "targets", "kept", "fraction"):
                    numbers = [r[key] for r in v if r[key] is not None]
                    if numbers:
                        for label, num in zip(("q25", "median", "q75"), np.quantile(numbers, [.25,.5,.75])):
                            item[f"{key}_{label}"] = float(num)
                out.append(item)
    csvout(path, out)


def score_question(row, a, pair, orig):
    import torch
    from text_ops import seed_for
    scores, audits, failures = [], [], {}
    data = list(pairs(row, "formal", a, pair.tok, orig))
    for kind in ARMS:
        arm = [item for item in data if item[0]["kind"] == kind]
        require(len(arm) == 2, "Missing paired observations")
        audits.extend(r[0] for r in arm)
        for flag in ("prefix_natural", "body_natural", "nonempty", "W150"):
            if not all(r[0][flag] for r in arm):
                failures[kind] = flag
                break
        if kind in failures:
            continue
        for info, contexts, ids, keep, _ in arm:
            j = info["sample"]
            seed = seed_for("p01d-M4", row["qid"], j)
            for k, ctx in enumerate(contexts):
                ref, sc, y = pair.forward(ctx["answer_context_ids"], ids)
                require(ref.shape == sc.shape and y.shape[1] == len(keep), "Scoring alignment")
                for mask in (False, True):
                    active = keep if mask else np.ones_like(keep)
                    if not active.any():
                        continue
                    idx = torch.as_tensor(active, device=y.device)
                    u,v,l = ref[:,idx],sc[:,idx],y[:,idx]
                    stats = pair.stats(u,v,l,seed)
                    stats["w1"] = pair.stat(v,v,l)
                    numbers = {alg:float(stats[alg]) for alg in ALGS}
                    require(all(np.isfinite(z) for z in numbers.values()), "Nonfinite M4 statistic")
                    scores.append(dict(kind=kind, answer=j, prefix=k, masked=mask, seed=seed,
                                       retained=int(active.sum()), mask_hash=digest(active.tolist()), **numbers))
                    del u,v,l
                del ref,sc,y
        if any(not r[0]["kept"] for r in arm):
            failures[kind] = "empty_mask"
    return dict(qid=row["qid"], dataset=row["dataset"], domain=row["domain"],
                scores=scores, audits=audits, failures=failures)


def effects(record, kind, masked):
    rows = [r for r in record["scores"] if r["kind"] == kind and r["masked"] == masked]
    table = {(r["answer"], r["prefix"]): r for r in rows}
    require(len(rows) == len(table), "Duplicate cell")
    if set(table) != {(0,0),(1,0),(0,1),(1,1)}:
        require(kind in record["failures"], "Undiagnosed incomplete matrix")
        return None
    for i in (0,1):
        for key in ("retained", "mask_hash", "seed"):
            require(table[i,0][key] == table[i,1][key], "Cross-prefix mask or seed drift")
    return np.asarray([(table[0,0][k]+table[1,1][k]-table[0,1][k]-table[1,0][k])/2 for k in ALGS])


def estimate(rows, repeats):
    # rows are ((dataset,domain), [M_think, M_plan, difference], ...). Shared indices for all columns.
    by = defaultdict(list)
    for key,v in rows:
        by[key].append(v)
    mean = np.mean([v for _,v in rows],axis=0)
    if len(rows) < 2 or any(len(g)<2 for g in by.values()):
        return mean, None
    rng = np.random.default_rng(20261212)
    estimates = np.zeros((repeats,*mean.shape))
    for key in sorted(by):
        x = np.array(by[key])
        estimates += x[rng.integers(len(x),size=(repeats,len(x)))].sum(axis=1)/len(rows)
    return mean, np.quantile(estimates,[.025,.975],axis=0)


def summarize(records, dest, repeats):
    quality([z for r in records for z in r["audits"]], dest/"m4_formal_quality.csv")
    coverage, stats, checks = [], [], []
    for ds in ("RAID","HC3","all"):
        group = [r for r in records if ds in ("all",r["dataset"])]
        stable = []
        for r in group:
            values = [effects(r,k,m) for m in (False,True) for k in ARMS]
            if all(v is not None for v in values):
                t0,p0,t1,p1 = values
                stable.append(((r["dataset"],r["domain"]),np.stack([t0-p0,t1-p1,(t1-p1)-(t0-p0)])))
        if stable:
            mean,ci = estimate(stable,repeats)
            for i,name in enumerate(("bare_difference","masked_difference","masked_minus_bare")):
                for j,alg in enumerate(ALGS):
                    checks.append(dict(dataset=ds,n=len(stable),metric=name,algorithm=alg,
                                       mean=float(mean[i,j]),lo=ci[0,i,j] if ci is not None else None,
                                       hi=ci[1,i,j] if ci is not None else None))
        else:
            checks.append(dict(dataset=ds,n=0,status="unavailable"))
        for flag in (False,True):
            pools = defaultdict(list)
            reasons = Counter()
            for r in group:
                key = r["dataset"],r["domain"]
                t,p = [effects(r,k,flag) for k in ARMS]
                for k,v in zip(ARMS,(t,p)):
                    if v is not None:
                        pools[k].append((key,v))
                    else:
                        reasons[f"{k}_{r['failures'][k]}"] += 1
                if t is not None and p is not None:
                    pools["paired"].append((key,np.stack([t,p,t-p])))
            counts = Counter(":".join(k) for k,_ in pools["paired"])
            coverage.append(dict(dataset=ds,masked=flag,eligible=len(group),think=len(pools["think"]),
                                 plan=len(pools["plan"]),common=len(pools["paired"]),
                                 paired_by_stratum=encode(counts),missing=encode(reasons)))
            for pool in ("think","plan","paired"):
                current = pools[pool]
                if not current:
                    stats.append(dict(dataset=ds,masked=flag,pool=pool,n=0,status="unavailable"))
                    continue
                vals = current if pool == "paired" else [(k,v[None,:]) for k,v in current]
                mean, ci = estimate(vals,repeats)
                metrics = ARMS + ("think_minus_plan",) if pool=="paired" else (pool,)
                for i, metric in enumerate(metrics):
                    for j,alg in enumerate(ALGS):
                        stats.append(dict(dataset=ds,masked=flag,pool=pool,n=len(current),metric=metric,algorithm=alg,
                                          mean=float(mean[i,j]),lo=ci[0,i,j] if ci is not None else None,
                                          hi=ci[1,i,j] if ci is not None else None, reps=repeats if ci is not None else 0,
                                          status="exploratory" if ci is not None else "stratum_too_small"))
    csvout(dest/"m4_effects.csv",stats)
    csvout(dest/"m4_coverage.csv",coverage)
    csvout(dest/"m4_common_masking.csv",checks)


def compare_true(records, historical, dest):
    # Regression diagnostic, never discard a question because numbers differ.
    with historical.open(encoding="utf8",newline="") as stream:
        src=[r for r in csv.DictReader(stream) if r["kind"]=="think"]
    table={(r["qid"],r["masked"],r["alg"]):float(r["M"]) for r in src}
    require(len(table)==len(src)==len(records)*6, "Unexpected historical think coverage")
    output=[]
    for masked in (False,True):
        vals=[(r["qid"],effects(r,"think",masked)) for r in records]
        for j,k in enumerate(ALGS):
            e=[abs(v[j]-table[q,str(masked),k]) for q,v in vals if v is not None]
            output.append(dict(algorithm=k,masked=masked,expected=len(records),n=len(e),
                          max_abs_error=max(e,default=None),mean_abs_error=float(np.mean(e)) if e else None,
                          count_above_1e_4=sum(z>1e-4 for z in e)))
    csvout(dest/"m4_true_regression.csv",output)


def run(a):
    sys.path[:0] = [str(CODE/"p01d"),str(CODE/"p01")]
    os.environ["BASE_DIR"] = str(a.base)
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    warm, formal = splits(a.base)
    orig = original(a.base, formal)
    a.lock = fingerprint(a,warm,formal,orig)
    if a.stage != "warm":
        validate_review(a)
    if a.stage == "summary":
        records = [question_cache(a, r, orig, None) for r in formal]
        summarize(records, a.out, a.reps)
        compare_true(records,a.base/"runs/P01d/report/m4_question_level.csv",a.out)
        return
    import torch
    n_cards = 2 if a.stage == "score" else 1
    require(os.environ.get("CUDA_VISIBLE_DEVICES") and torch.cuda.device_count() == n_cards, "Explicit GPU allocation required")
    started = time.monotonic()
    if a.stage in ("warm","generate"):
        is_warm = a.stage=="warm"
        generate(a, warm if is_warm else formal,"warm" if is_warm else "formal",orig)
    else:
        from m2_templates import Pair
        pair = Pair("Q")
        require(pair.tok.get_vocab() == pair.bt.get_vocab(), "Incompatible tokenizer vocabularies")
        with torch.inference_mode():
            for r in formal:
                question_cache(a,r,orig,pair)
    atomic(a.out/f"m4_timing_{a.stage}.json",encode(dict(elapsed_seconds=time.monotonic()-started,
           peak_allocated_MiB=[torch.cuda.max_memory_allocated(i)/2**20 for i in range(n_cards)], manifest=a.lock)))


def question_cache(a,row,orig,pair):
    q = row["qid"]
    key = [a.lock, q] + [hashfile(a.work/f"formal/{arm}/{q}.json") for arm in ("plan","body")]
    return cached(a.work/"scores"/f"{q}.json",key,
                  (lambda: score_question(row,a,pair,orig)) if pair is not None else None)


def main():
    import fcntl
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base","out","work"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--stage",choices=("warm","generate","score","summary"),required=True)
    p.add_argument("--reps",type=int,default=5000)
    a = p.parse_args()
    a.base,a.work,a.out = a.base.resolve(),a.work.resolve(),a.out.resolve()
    require(a.reps>=1000,"At least 1000 bootstrap draws")
    runs = (a.base/"runs").resolve()
    for path in (a.work,a.out):
        suffix = path.relative_to(runs).parts
        require(suffix and suffix[0].startswith("P01e"),"Use a P01e directory under BASE_DIR/runs")
    require(not a.work.is_relative_to(a.out) and not a.out.is_relative_to(a.work), "Separate work and report paths")
    os.umask(0o077)
    a.work.mkdir(exist_ok=True,parents=True)
    a.out.mkdir(exist_ok=True,parents=True)
    with (a.work/"m4.lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(a)


if __name__ == "__main__":
    main()
