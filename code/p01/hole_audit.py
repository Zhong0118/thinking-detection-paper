"""Check §0.4 reference counts and write separate flags for the frozen human splits."""
import csv
import json
import sys
from collections import defaultdict

from prepare_data import DATA, DOMAINS, SPLITS, save_jsonl
from text_ops import clean, has_hole, window


def counts(records, sidecar=None):
    totals = defaultdict(lambda: {w: [0, 0] for w in ("W150", "W300")})
    flags = []
    for domain, qid, text in records:
        row = dict(domain=domain, qid=qid)
        for n in (150, 300):
            w = f"W{n}"
            part = window(text, n)
            row[w] = None if part is None else has_hole(part)
            if part is not None:
                totals[domain][w][0] += row[w]
                totals[domain][w][1] += 1
        flags.append(row)
    if sidecar:
        save_jsonl(sidecar, flags)
    return dict(totals)


def frozen(dataset, split):
    with (SPLITS / f"{dataset}-{split}.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            yield r["domain"], r["qid"], r["cleaned"]


def raid_rows():
    csv.field_size_limit(sys.maxsize)
    with (DATA / "train.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if r["model"] == "human" and r["attack"] == "none" and r["domain"] in DOMAINS:
                yield r["domain"], r["id"], clean(r["generation"])[0]


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        sample = counts(raid_rows()) | counts(frozen("HC3","calibration"))
        actual = {k: v["W150"] for k,v in sample.items()}
        print(sample, flush=True)
        assert actual == {"wiki":[409,1776], "books":[16,1778], "news":[4,1723], "reddit_eli5":[14,4996]}, actual
        (SPLITS/"hole-reference.json").write_text(json.dumps(sample,indent=2))
    else:
        dataset, = sys.argv[1:]
        totals = {s:counts(frozen(dataset,s), SPLITS/f"{dataset}-{s}-holes.jsonl") for s in ("calibration","human_test")}
        (SPLITS/f"{dataset}-hole-counts.json").write_text(json.dumps(totals,indent=2))
