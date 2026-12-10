"""Audit pinned source files, write descriptive tables, fixed ID lists and the data card on school."""
import csv
from array import array
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from itertools import combinations
import heapq
import json
import os
import re

import numpy as np

from eval_b import checked_intervals
from fetch_data import ROOT, RELEASES

REPORT = ROOT.parent / "runs/P02/report"
SEED = 20261208
TAG = re.compile(r"</?AI_(?:Start|End)>", re.I)
OPEN, CLOSE = "<AI_Start>", "</AI_End>"
KINDS = ("human", "ai", "mixed", "unknown")
MEASURES = ("document_chars", "document_words", "ai_spans_per_doc", "mixed_ai_char_fraction",
            "ai_span_chars", "ai_span_words")
Q = ("min", "p25", "p50", "p75", "p95", "max")
CSV_LIMIT = 2**28
csv.field_size_limit(CSV_LIMIT)


def key(seed, doc_id):
    return sha256(f"{seed}\0{doc_id}".encode()).digest()


def csv_out(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


def tagged(text, intervals, opening=OPEN, closing=CLOSE):
    pieces = []
    pos = 0
    for a, b in intervals:
        pieces.extend((text[pos:a], opening, text[a:b], closing))
        pos = b
    return "".join(pieces) + text[pos:]


def read_tags(raw):
    pieces, intervals = [], []
    prev = offset = 0
    start = None
    for m in TAG.finditer(raw):
        pieces.append(raw[prev:m.start()])
        offset += m.start() - prev
        token = m.group()
        if token == OPEN and start is None:
            start = offset
        elif token == CLOSE and start is not None and start < offset:
            intervals.append((start, offset))
            start = None
        else:
            if token == CLOSE and start == offset:
                reason = "空 AI 区间"
            elif token == OPEN and start is not None:
                reason = "AI 起始标签嵌套"
            elif token == CLOSE:
                reason = "AI 结束标签缺少起点"
            else:
                reason = "非发布格式的 AI 标签"
            raise ValueError(f"{reason} {token} 在原串 {m.start()}，当前打开位置 {start}")
        prev = m.end()
    if start is not None:
        raise ValueError(f"原串末尾标签未闭合，打开位置 {start}")
    pieces.append(raw[prev:])
    return "".join(pieces), intervals


def kind(text, spans):
    """Ignore uncovered layout whitespace for document class. All characters count in coverage."""
    if not any(text[a:b].strip() for a, b in spans):
        return "human"
    prev = 0
    for a, b in spans:
        if text[prev:a].strip():
            return "mixed"
        prev = b
    return "mixed" if text[prev:].strip() else "ai"


@dataclass
class Row:
    dataset: str
    split: str
    lang: str
    domain: str
    generator: str
    doc_id: str
    text: str
    spans: list
    label: str = "unknown"
    source: str = ""
    version: str = ""
    error: str = ""
    reported_fraction: float | None = None
    offset: tuple | None = None


def gap_offset(x):
    """Independent anchors only when both literal sides of one placeholder survive unchanged."""
    if x["prompt_type"] != "fill_gaps" or len(x["ai_char_intervals"]) != 1:
        return None
    delim = "Текст: " if x["lang"] == "ru" else "Text: "
    _, sep, template = (x["prompt"] or "").rpartition(delim)
    if not sep or template.count("<SENTENCE>") != 1:
        return None
    left, right = template.split("<SENTENCE>")
    text = x["text"]
    if not (text.startswith(left) and text.endswith(right) and len(left)+len(right) <= len(text)):
        return None
    a, b = x["ai_char_intervals"][0]
    return a-len(left), b-(len(text)-len(right))


def read_rows(dataset, root):
    if dataset == "LLMTrace":
        for split in ("train", "valid", "test"):
            with (root / f"{split}.jsonl").open(encoding="utf-8") as f:
                for i, line in enumerate(f, 1):
                    x = json.loads(line)
                    r = Row(dataset, split, {"eng": "en", "ru": "ru"}[x["lang"]], x["data_type"],
                            x["model"] or "(none)", f"LLMTrace/{split}/{i}", x["text"],
                            x["ai_char_intervals"], x["label"], x["topic_id"])
                    r.offset = gap_offset(x)
                    try:
                        r.spans = checked_intervals(r.spans, len(r.text))
                        # The publisher explicitly defines pure AI by full character coverage.
                        n_ai = sum(b-a for a, b in r.spans)
                        geometry = "human" if not n_ai else ("ai" if n_ai == len(r.text) else "mixed")
                        if r.offset not in (None, (0, 0)):
                            raise ValueError(f"单缺口原文锚点的起止偏差 {r.offset}")
                        if geometry != r.label:
                            raise ValueError(f"文档标签 {r.label}，字符区间覆盖 {n_ai}/{len(r.text)}")
                    except ValueError as e:
                        r.error = str(e)
                    yield r
    elif dataset == "DAMASHA":
        with (root / "DAMASHA_Final_No_ADV.csv").open(encoding="utf-8", newline="") as f:
            for i, x in enumerate(csv.DictReader(f), 1):
                raw = x["hybrid_text"]
                r = Row(dataset, "No_ADV", "und", "(unknown)", "(unknown)", f"DAMASHA/No_ADV/{i}", "", [])
                try:
                    r.text, r.spans = read_tags(raw)
                    if not r.text or bool(r.spans) != (x["has_pair "].strip() == "1"):
                        raise ValueError("has_pair 与可解析的非空 AI 区间不符")
                    r.label = kind(r.text, r.spans)
                except ValueError as e:
                    r.error = str(e)
                    r.text = TAG.sub("", raw)  # length only; no inferred authorship
                yield r
    else:
        import pyarrow as pa
        import pyarrow.parquet as pq
        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
        files = sorted(p.with_suffix("") for p in root.glob("viewer/default/*/*.parquet.sha256"))
        # These 40 data shards are the pinned default config. Viewer copies and ablations are separate.
        if Counter(f.parent.name for f in files) != {"dev": 12, "test": 16, "train": 12}:
            raise RuntimeError("OpAI requires 40 verified shards")
        for path in files:
            cols = ["split", "domain", "generator", "record_id", "text", "ai_spans_char",
                    "document_hash_id", "version", "subset", "text_tagged", "ai_char_ratio"]
            batches = pq.ParquetFile(path).iter_batches(batch_size=128, columns=cols, use_threads=False)
            for batch in batches:
                for x in batch.to_pylist():
                    r = Row(dataset, x["split"], "en", x["domain"], x["generator"], x["record_id"],
                            x["text"] or "", [], source=x["document_hash_id"],
                            version=x["version"])
                    try:
                        if r.split != path.parent.name or x["subset"] != "main" or not r.text:
                            raise ValueError("文件 split/subset 或正文缺失")
                        r.spans = checked_intervals(json.loads(x["ai_spans_char"]), len(r.text))
                        if tagged(r.text, r.spans) != x["text_tagged"]:
                            plain, native = read_tags(x["text_tagged"] or "")
                            if plain == r.text and len(native) == len(r.spans):
                                deltas = {(a-c, b-d) for (a,b),(c,d) in zip(r.spans, native)}
                                if len(deltas) == 1:
                                    r.offset = deltas.pop()
                            raise ValueError("由字符坐标重建的标签正文与 text_tagged 不同")
                        if not np.isclose(sum(b-a for a, b in r.spans) / len(r.text),
                                          float(x["ai_char_ratio"]), atol=1e-7, rtol=0):
                            r.reported_fraction = float(x["ai_char_ratio"])
                        r.label = kind(r.text, r.spans)
                        if r.version == "v0" and r.spans:
                            raise ValueError("v0 有 AI 字符区间")
                    except (TypeError, ValueError) as e:
                        r.error = str(e)
                    yield r


@dataclass
class Stats:
    labels: Counter = field(default_factory=Counter)
    failed: int = 0
    values: dict = field(default_factory=lambda: {m: array("d") for m in MEASURES})

    def add(self, r, data):
        if r.error:
            self.failed += 1
            return
        self.labels[r.label] += 1
        for metric, values in data.items():
            self.values[metric].extend(values)

    def record(self, dimensions):
        n = self.labels.total()
        d = dict(zip(("dataset", "split", "language", "domain", "generator"), dimensions))
        d.update(documents=n+self.failed, invalid_rows=self.failed, span_valid_rows=n)
        for k in KINDS:
            d[k] = self.labels[k]
            d[k+"_fraction"] = round(self.labels[k]/n, 8) if n else ""
        d["ai_spans_total"] = len(self.values["ai_span_chars"])
        for m, vals in self.values.items():
            d[m+"_n"] = len(vals)
            if vals:
                a = np.frombuffer(vals, dtype=np.float64)
                quantiles = np.percentile(a, [0, 25, 50, 75, 95, 100])
                d.update({f"{m}_{q}": round(float(v), 8) for q, v in zip(Q, quantiles)})
                d[m+"_mean"] = round(float(a.mean()), 8)
            else:
                d.update({f"{m}_{q}": "" for q in (*Q, "mean")})
        return d


def measurements(r):
    d = dict(document_chars=[len(r.text)], document_words=[len(r.text.split())])
    if not r.error:
        lengths = [b-a for a, b in r.spans]
        d.update(ai_spans_per_doc=[len(lengths)], ai_span_chars=lengths,
                 ai_span_words=[len(r.text[a:b].split()) for a, b in r.spans])
        if r.label == "mixed":
            d["mixed_ai_char_fraction"] = [sum(lengths)/len(r.text)]
    return d


def split_gate(n, bad, systematic):
    return n > 0 and bad * 100 < n and not systematic


def topic_audit(topics, valid_en):
    # Source overlap includes rejected rows. Exclude train/test topics across languages.
    overlap = []
    pools = {}
    for scope in ("all", "en"):
        pools = {split: Counter(topic for _, lang, topic in rows if topic and
                                (scope == "all" or lang == "en")) for split, rows in topics.items()}
        for left, right in combinations(("train", "valid", "test"), 2):
            common = pools[left].keys() & pools[right].keys()
            overlap.append(dict(scope=scope, left=left, right=right, shared_topics=len(common),
                                left_rows=sum(pools[left][t] for t in common),
                                right_rows=sum(pools[right][t] for t in common)))
    disjoint = {}
    if any(row["shared_topics"] for row in overlap):
        train = {t for _, _, t in topics["train"] if t}
        test = {t for _, _, t in topics["test"] if t}
        for split, exclude in (("valid", train | test), ("test", train)):
            disjoint[split] = [i for i, lang, t in topics[split]
                               if lang == "en" and i in valid_en and t and t not in exclude]
    return overlap, disjoint


def collect(dataset, root):
    groups, summary = defaultdict(Stats), defaultdict(Stats)
    samples, issues, ids = [], [], defaultdict(list)
    seen_ids, sources, digests, generators, mixed_gens = set(), set(), set(), set(), set()
    human_candidates, ratios = [], []
    versions = Counter()
    topics = defaultdict(list)
    signatures = defaultdict(Counter)
    owner = {}
    for r in read_rows(dataset, root):
        if r.doc_id in seen_ids:
            raise ValueError(f"Duplicate document ID in {dataset}: {r.doc_id}")
        seen_ids.add(r.doc_id)
        scope = (r.split, r.lang)
        if dataset == "LLMTrace":
            topics[r.split].append((r.doc_id, r.lang, (r.source or "").strip()))
        if r.offset is not None:
            signatures[scope][r.offset] += 1
        dims = (r.dataset, r.split, r.lang, r.domain, r.generator)
        data = measurements(r)
        groups[dims].add(r, data)
        summary[dims[:3] + ("*", "*")].add(r, data)
        if r.label != "human" and r.generator not in ("(none)", "(unknown)"):
            generators.add(r.generator)
            if r.label == "mixed":
                mixed_gens.add(r.generator)
        versions[r.version, r.label] += 1
        if r.reported_fraction is not None:
            ratios.append(dict(doc_id=r.doc_id, split=r.split, version=r.version, published=r.reported_fraction,
                               measured=sum(b-a for a,b in r.spans)/len(r.text)))
        if r.error:
            issues.append(dict(dataset=dataset, doc_id=r.doc_id, split=r.split, language=r.lang,
                               text_chars=len(r.text), issue=r.error, source=r.source))
        elif r.label == "mixed":
            priority = -int.from_bytes(key(SEED, r.doc_id), "big")
            item = (priority, r.doc_id, r)
            if len(samples) < 10:
                heapq.heappush(samples, item)
            elif priority > samples[0][0]:
                heapq.heapreplace(samples, item)
        if dataset == "OpAI" and r.split == "test":
            sources.add(r.source)
            digests.add(sha256(r.text.encode()).digest())
        if r.error:
            continue
        names = []
        if r.label == "human":
            names.append(f"{dataset}_{r.split}_{r.lang}_human")
        if dataset == "LLMTrace" and r.lang == "en" and r.split in ("valid", "test"):
            names.append(f"LLMTrace_{'dev' if r.split == 'valid' else 'test'}_en")
        if dataset == "DAMASHA" or (dataset == "OpAI" and r.split == "test"):
            names.append(dataset+"_test")
        for name in names:
            ids[name].append(r.doc_id)
            owner[name] = scope
        if dataset == "OpAI" and r.split == "dev" and r.label == "human":
            human_candidates.append((r.doc_id, r.source, sha256(r.text.encode()).digest()))

    gates = []
    enabled = {}
    for (_, split, lang, _, _), bucket in sorted(summary.items()):
        hist = signatures[split, lang]
        # Repeated identical shifts against independent text anchors require withholding this scope.
        shifts = {delta:n for delta,n in hist.items() if delta != (0, 0) and n > 1}
        systematic = bool(shifts)
        total = bucket.labels.total() + bucket.failed
        enabled[split, lang] = split_gate(total, bucket.failed, systematic)
        gates.append(dict(dataset=dataset, split=split, language=lang, documents=total,
                          rejected=bucket.failed, valid=total-bucket.failed, invalid_fraction=bucket.failed/total,
                          repeated_offsets=str(shifts), anchored=hist.total(), right_plus_four=hist[0, 4], systematic=systematic,
                          status="active" if enabled[split, lang] else "blocked"))
    if dataset == "OpAI" and enabled.get(("dev","en")) and enabled.get(("test","en")):
        owner["OpAI_calibration_human"] = ("dev","en")
        for doc_id, src, digest in sorted(human_candidates, key=lambda x: key(SEED, x[0])):
            if src not in sources and digest not in digests:
                ids["OpAI_calibration_human"].append(doc_id)
                sources.add(src)
                digests.add(digest)
    overlap = []
    if dataset == "LLMTrace":
        valid_en = set(ids["LLMTrace_dev_en"]) | set(ids["LLMTrace_test_en"])
        overlap, strict = topic_audit(topics, valid_en)
        for split, values in strict.items():
            name = f"LLMTrace_{'dev' if split=='valid' else 'test'}_en_topic_disjoint"
            ids[name] = values
            human = set(ids[f"LLMTrace_{split}_en_human"])
            ids[name+"_human"] = [i for i in values if i in human]
            owner[name] = owner[name+"_human"] = (split, "en")
    if dataset == "DAMASHA":
        ids.setdefault("DAMASHA_No_ADV_und_human", [])
        owner["DAMASHA_No_ADV_und_human"] = ("No_ADV", "und")
    ids = {k:v for k,v in ids.items() if k in owner and enabled[owner[k]]}
    return (groups, summary, sorted(samples, reverse=True), issues, ids,
            (len(generators), len(mixed_gens)), versions, ratios, gates, overlap)


def save_ids(name, values):
    folder = REPORT/"splits"
    folder.mkdir(parents=True, exist_ok=True)
    ordered = sorted(values, key=lambda x: key(SEED, x))
    (folder / (name+".txt")).write_text("".join(x+"\n" for x in ordered))


def file_inventory():
    rows = []
    for dataset, (repo, rev) in RELEASES.items():
        dest = ROOT / dataset / rev
        for sidecar in sorted(dest.rglob("*.sha256")):
            f = sidecar.with_suffix("")
            rel = f.relative_to(dest).as_posix()
            rows.append(dict(dataset=dataset, revision=rev, file=rel, bytes=f.stat().st_size,
                             sha256=sidecar.read_text().strip(), url=f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{rel}"))
    dest = ROOT / "C-HAT/publication"
    for f in sorted(p for p in dest.rglob("*") if p.is_file()):
        rel = f.relative_to(dest).as_posix()
        rows.append(dict(dataset="C-HAT", revision="2026-10-09T07:12:33Z (sourceCommitDate)",
                         file=rel, bytes=f.stat().st_size, sha256=sha256(f.read_bytes()).hexdigest(),
                         url=f"https://anonymous.4open.science/api/repo/anonymous-submission-D407/file/{rel}"))
    return rows


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.nice(0) < 10:
        raise RuntimeError("Run on CPU with nice -n 10")
    from report_card import write_card
    all_groups, all_summary, all_issues, audits, membership = [], [], [], {}, []
    ratios_all, decisions, overlaps = [], [], []
    for dataset, (_, rev) in RELEASES.items():
        groups, summary, samples, issues, ids, gens, versions, ratios, gates, overlap = collect(dataset, ROOT/dataset/rev)
        decisions.extend(gates)
        overlaps.extend(overlap)
        ratios_all.extend(ratios)
        for stats, out in ((groups, all_groups), (summary, all_summary)):
            out.extend(v.record(k) for k, v in sorted(stats.items()))
        all_issues.extend(issues)
        for name, values in sorted(ids.items()):
            save_ids(name, values)
            membership.append(dict(dataset=dataset, path=name+".txt", documents=len(values),
                                   status="active" if values else "empty"))
        audits[dataset] = (samples, issues, gens, versions)
        print(dataset, len(groups), "groups,", len(issues), "invalid rows", flush=True)
    active = [m["path"] for m in membership if m["status"] == "active"]
    (REPORT / "splits/划分状态.txt").write_text(
        f"固定种子 {SEED}。可用于评测的 ID 清单数 {len(active)}。\n"
        "source_only/ 为首轮冻结的来源清单，包含异常行，仅供按 ID 回查。\n"
        "预定开发集：LLMTrace 英文 valid。预定测试集：LLMTrace 英文 test、DAMASHA、"
        "OpAI-Bench 官方 test。C-HAT-Bench 因许可未明确停用。\n"
        "各来源的人写 ID 作为独立清单。空文件表示该已核验来源中没有可确认的纯人写文档。\n"
        "逐清单计数及状态见 ../stats/split_inventory.csv。活动清单如下。\n" +
        "".join(name+"\n" for name in active), encoding="utf-8")
    stats = REPORT/"stats"
    for name, rows in (("group_stats", all_groups), ("split_language", all_summary), ("files", file_inventory()),
                       ("split_inventory", membership), ("split_decisions", decisions), ("llmtrace_topic_overlap", overlaps)):
        csv_out(stats/(name+".csv"), rows[0].keys(), rows)
    csv_out(stats/"alignment_issues.csv", ("dataset", "doc_id", "split", "language", "text_chars", "issue", "source"), all_issues)
    csv_out(stats/"coverage_disagreements.csv", ("doc_id", "split", "version", "published", "measured"), ratios_all)
    write_card(REPORT, all_summary, audits, membership, len(ratios_all), decisions, overlaps)


if __name__ == "__main__":
    main()

