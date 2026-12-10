"""Read the complete frozen input on school and construct the P01 question splits."""
import argparse
import csv
import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from text_ops import SUFFIX, TRACES, clean, detokenize, seed_for, trace_counts, window


ROOT = Path(os.environ["BASE_DIR"])
DATA = ROOT / "data/p01"
RUN = ROOT / "runs/P01"
SPLITS = RUN / "splits"
DOMAINS = ("news", "books", "wiki")


def save_jsonl(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp.replace(path)


def sample(rows, count, *seed_parts):
    return random.Random(seed_for(*seed_parts)).sample(sorted(rows, key=lambda r: r["qid"]), count)


def read_hc3():
    from sacremoses import MosesDetokenizer
    moses = MosesDetokenizer(lang="en")
    by_question = {}
    counts = Counter()
    with (DATA / "reddit_eli5.jsonl").open() as f:
        for line in f:
            record = json.loads(line)
            question = clean(detokenize(record["question"], moses))[0]
            answers = record["human_answers"]
            counts["source_records"] += 1
            counts["source_human_answers"] += len(answers)
            if "URL_" in record["question"]:
                counts["excluded_url_questions"] += 1
                continue
            answers = [detokenize(t, moses) for t in answers if not TRACES["placeholder"].search(t)]
            if not answers:
                continue
            longest = max(answers, key=lambda t: len(clean(t)[0].split()))
            nwords = len(clean(longest)[0].split())
            counts["records_150"] += nwords >= 150
            counts["records_300"] += nwords >= 300
            existing = by_question.get(question)
            if existing is None or nwords > existing["words_raw"]:
                qid = "hc3-" + hashlib.sha256(question.encode()).hexdigest()
                by_question[question] = dict(dataset="HC3", domain="reddit_eli5", qid=qid,
                                             title=question, human=longest, words_raw=nwords)
    return list(by_question.values()), {"reddit_eli5": "{title}"}, [], dict(counts)


def read_raid():
    csv.field_size_limit(sys.maxsize)
    human, gpt4 = [], []
    prompts = defaultdict(dict)
    model_counts = Counter()
    with (DATA / "train.csv").open(newline="") as f:
        reader = csv.DictReader(f)
        required = {"id", "source_id", "domain", "title", "model", "attack", "prompt", "generation"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("RAID columns differ: " + str(reader.fieldnames))
        for r in reader:
            m, domain = r["model"], r["domain"]
            if r["attack"] != "none" or domain not in DOMAINS:
                continue
            model_counts[m] += 1
            if m == "human":
                human.append(dict(dataset="RAID", domain=domain, qid="raid-" + r["id"],
                                  title=r["title"], human=r["generation"],
                                  words_raw=len(r["generation"].split())))
            elif m in ("chatgpt", "gpt4") or m.endswith("-chat"):
                if r["prompt"] and r["title"]:
                    prompts[(domain, m)][(r["title"], r["prompt"])] = None
                if m == "gpt4":
                    gpt4.append(dict(qid="smoke-" + r["id"], domain=domain, title=r["title"],
                                     text=r["generation"], source_id=r["source_id"]))
    for domain in DOMAINS:
        texts = [r["human"] for r in human if r["domain"] == domain]
        audit("RAID", domain, texts, list(TRACES), .05)
    check_traces("RAID")
    templates = {}
    evidence = {}
    for domain in DOMAINS:
        models = [m for d, m in prompts if d == domain]
        models.sort(key=lambda m: (({"chatgpt": 0, "gpt4": 1}).get(m, 2), m))
        for model in models:
            pairs = prompts[domain, model]
            candidate = next((p.replace(t, "{title}") for t, p in pairs if p.count(t) == 1), None)
            if candidate and all(candidate.replace("{title}", t) == p for t, p in pairs):
                templates[domain] = candidate
                evidence[domain] = {"model": model, "matched_title_prompt_pairs": len(pairs)}
                break
        if domain not in templates:
            raise ValueError(f"Cannot recover a verbatim single-title chat template for {domain}")
    return human, templates, gpt4, dict(clean_model_counts=model_counts, template_evidence=evidence)


def audit(dataset, domain, texts, names, limit):
    counts = trace_counts(texts, names)
    info = {"dataset": dataset, "domain": domain, "n": len(texts), "counts": counts,
            "rates": {k: v / len(texts) for k, v in counts.items()}, "limit": limit}
    (SPLITS / f"{dataset}-{domain}-traces.json").write_text(json.dumps(info, indent=2))
    print(info, flush=True)


def check_traces(dataset):
    for path in sorted(SPLITS.glob(f"{dataset}-*-traces.json")):
        info = json.loads(path.read_text())
        if any(rate > info["limit"] and (dataset, info["domain"], key) != ("RAID", "wiki", "punctuation")
               for key,rate in info["rates"].items()):
            raise SystemExit(f"P01 §9.6 {dataset} {info['domain']}: {info['rates']}")


def split(dataset, human, templates, candidates, stats):
    groups = defaultdict(list)
    for row in human:
        row["cleaned"], row["removed_fraction"] = clean(row["human"])
        if window(row["cleaned"], 150) is not None and not (dataset == "HC3" and "URL_" in row["title"]):
            groups[(row["domain"], row["title"])].append(row)
    eligible = [min(rows, key=lambda r: r["qid"]) for rows in groups.values()]
    test, warm, replacements = [], [], []
    review = Path(__file__).with_name("reviewed.json")
    decisions = json.loads(review.read_text()) if review.exists() else {}
    pending = []
    for domain in templates:
        pool = [r for r in eligible if r["domain"] == domain]
        ntest, nwarm = (100, 10) if dataset == "RAID" else (300, 30)
        ranked = sample(pool, len(pool), "test", dataset, domain)
        picked = []
        for row in ranked:
            key = row["qid"]
            if key not in decisions:
                pending.append({"qid": key, "domain": domain, "title": row["title"]})
            elif decisions[key]:
                replacements.append(dict(qid=key, domain=domain, title=row["title"], reason=decisions[key]))
                continue
            picked.append(row)
            if len(picked) == ntest + nwarm:
                break
        if len(picked) != ntest + nwarm:
            raise ValueError(f"Too few eligible questions in {domain}")
        test.extend(picked[:ntest])
        warm.extend(picked[ntest:])
    if pending:
        save_jsonl(SPLITS / f"{dataset}-review.jsonl", pending)
        raise SystemExit(f"Review {len(pending)} candidate titles before freezing")
    save_jsonl(SPLITS / f"{dataset}-replacements.jsonl", replacements)
    test_titles = {(r["domain"], r["title"]) for r in test + warm}
    seen = set()
    pool = []
    for r in human:
        if (r["domain"], r["title"]) in test_titles or window(r["cleaned"], 150) is None:
            continue
        digest = hashlib.sha256(r["cleaned"].encode()).hexdigest()
        if digest not in seen:
            seen.add(digest)
            pool.append(r)
    if len(pool) < 1500:
        raise SystemExit(f"P01 §9.3 {dataset} pool={len(pool)}")
    available = min(1000, len(pool) - 1500) // len(templates)
    quota = min(available, min(sum(r["domain"] == d for r in pool) for d in templates))
    human_test = []
    for domain in templates:
        human_test.extend(sample([r for r in pool if r["domain"] == domain], quota, "human_test", dataset, domain))
    held = {r["qid"] for r in human_test}
    calibration = [r for r in pool if r["qid"] not in held]
    if dataset == "HC3":
        audit(dataset, "calibration", [r["cleaned"] for r in calibration], list(TRACES)[:3], .01)
        check_traces(dataset)
    tables = []
    for domain in templates:
        rows = [r for r in calibration if r["domain"] == domain]
        nt, nw = (sum(r["domain"] == domain for r in group) for group in (test, warm))
        text = [clean(r["human"])[0] for r in rows]
        tables.append(dict(dataset=dataset, domain=domain,
                           human=sum(r["domain"] == domain for r in human),
                           eligible_titles=sum(r["domain"] == domain for r in eligible),
                           test=nt, warm=nw, human_test=sum(r["domain"]==domain for r in human_test), calibration=len(rows),
                           calibration_W150=sum(window(t, 150) is not None for t in text),
                           calibration_W300=sum(window(t, 300) is not None for t in text)))
    stats.update(domains=tables, templates=templates)
    (SPLITS / f"{dataset}-stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))
    print(json.dumps(tables, ensure_ascii=False), flush=True)
    if sum(t["calibration_W150"] for t in tables) < 1500:
        raise SystemExit(f"P01 §9.3 {dataset}: fewer than 1500 human calibration texts at W150")
    for row in human:
        row["user"] = templates[row["domain"]].replace("{title}", row["title"]) + "\n\n" + SUFFIX
    for name, rows in (("test", test), ("warm", warm), ("calibration", calibration), ("human_test", human_test)):
        save_jsonl(SPLITS / f"{dataset}-{name}.jsonl", rows)
    if dataset == "RAID":
        gpt4 = [r for r in candidates if (r["domain"], r["title"]) not in test_titles]
        if len(gpt4) < 200:
            raise ValueError(f"RAID: only {len(gpt4)} eligible GPT-4 smoke rows")
        smoke = [dict(qid=r["qid"], text=r["text"], ai=1)
                 for r in sample(gpt4, 200, "smoke", "gpt4")]
        smoke += [dict(qid=r["qid"], text=r["human"], ai=0)
                  for r in sample(calibration, 200, "smoke", "human")]
        save_jsonl(SPLITS / "RAID-smoke.jsonl", smoke)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["HC3", "RAID"])
    dataset = parser.parse_args().dataset
    SPLITS.mkdir(parents=True, exist_ok=True)
    split(dataset, *(read_hc3() if dataset == "HC3" else read_raid()))
