"""CPU evaluation of character scores in Unicode code-point coordinates [start, end).

evaluate(calibration, documents, char_threshold=..., protocol=...) accepts mappings with
doc_id, text, scores, ai_char_intervals. Feed only disjoint, pure-human calibration rows.
For DAMASHA supply the evaluated native token_offsets (including all content tokens,
excluding padding/special tokens); character scores and masks project via their first
covered character. damasha_spans() also accepts native token labels directly.
All thresholds are strict (>). Undefined ratios/unsupported calibration return None.
"""
from collections import Counter
import math
from numbers import Integral

import numpy as np
from scipy.stats import spearmanr


def ratio(a, b):
    return float(a / b) if b else None


def vector(values, name):
    v = np.asarray(values, dtype=float)
    if v.ndim != 1 or not len(v) or not np.isfinite(v).all():
        raise ValueError(f"{name} must be a nonempty finite score vector")
    return v


# Copied from ../小论文选题/检出限验证/lod_validate.py, conformal (project-relative).
def conformal(vals, alpha):
    vals = np.sort(vals)
    k = math.ceil((len(vals) + 1) * (1 - alpha)) - 1
    return None if k >= len(vals) else float(vals[k])


# Copied from ../小论文选题/检出限验证/lod_validate.py, auroc (average ranks at ties).
def auroc(pos, neg):
    if not len(pos) or not len(neg):
        return None
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    sv = allv[order]
    ranks = np.empty(len(allv))
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


# Copied from ../sparse-authorship-paper/highlight_review/evaluate.py, spans.
def spans(mask):
    changes = np.diff(np.r_[False, mask, False].astype(np.int8))
    return zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1))


# From ../sparse-authorship-paper/highlight_review/evaluate.py, describe and document.
# Only the FP partition is needed here. The upstream document() removes whitespace first.
def fp_components(ai, high):
    c = Counter()
    for start, end in spans(high):
        pos = np.flatnonzero(ai[start:end])
        if not len(pos):
            c["whole"] += int(end - start)
        else:
            left, right = int(pos[0]), int(end - start - 1 - pos[-1])
            c["edge"] += left + right
            c["inside"] += int(end - start - len(pos)) - left - right
    return c


def fp_report(counts):
    return dict(overlapping_span=counts["edge"] + counts["inside"],
                isolated_span=counts["whole"], edge=counts["edge"], inside=counts["inside"])


def aggregate(values, method="max", top_k=5):
    if callable(method):
        score = float(method(values))
    elif method == "max":
        score = float(np.max(values))
    elif method == "mean":
        score = float(np.mean(values))
    elif method == "top_k" and isinstance(top_k, Integral) and top_k > 0:
        k = min(top_k, len(values))
        score = float(np.partition(values, len(values) - k)[-k:].mean())
    else:
        raise ValueError("Use max, mean, top_k (k >= 1), or a callable")
    if not math.isfinite(score):
        raise ValueError("Nonfinite document score")
    return score


def checked_intervals(intervals, n):
    result = []
    last = 0
    for a, b in intervals:
        if not (isinstance(a, Integral) and isinstance(b, Integral) and last <= a < b <= n):
            raise ValueError(f"Invalid interval {(a, b)} after {last} for length {n}")
        result.append((int(a), int(b)))
        last = b
    return result


def overlap_edges(gold, predicted):
    """Linear sweep over two sorted sets of disjoint half-open intervals."""
    i = j = 0
    while i < len(gold) and j < len(predicted):
        a, b = gold[i]
        c, d = predicted[j]
        common = min(b, d) - max(a, c)
        if common > 0:
            yield i, j, float(common / (max(b, d) - min(a, c)))
        if b <= d:
            i += 1
        if d <= b:
            j += 1


def span_counts(gold, predicted, protocol):
    """LLMTrace App. O.1; DAMASHA Sec. 4; generic one-to-one IoU>=0.5 otherwise."""
    edges = list(overlap_edges(gold, predicted))
    best_gold = np.zeros(len(gold))
    for i, _, iou in edges:
        best_gold[i] = max(best_gold[i], iou)
    c = Counter(gold=len(gold), predicted=len(predicted), best_gold_iou_sum=float(best_gold.sum()))
    if protocol == "llmtrace":
        deg_g = Counter(i for i, _, _ in edges)
        deg_p = Counter(j for _, j, _ in edges)
        pairs = [v for i, j, v in edges if deg_g[i] == deg_p[j] == 1]
        c.update(good=sum(v >= .8 for v in pairs), poor=sum(v < .8 for v in pairs),
                 fp=len(predicted) - len(deg_p), fn=len(gold) - len(deg_g),
                 over=sum(n > 1 for n in deg_g.values()), under=sum(n > 1 for n in deg_p.values()))
    elif protocol == "damasha":
        for t in (.3, .5, .7, .9):
            c["gold", t] = int(sum(best_gold >= t))
            c["pred", t] = len({j for _, j, v in edges if v >= t})
    elif protocol == "generic":
        matched_gold, matched_pred = set(), set()
        for i, j, v in sorted(edges, key=lambda e: -e[2]):
            if v >= .5 and i not in matched_gold and j not in matched_pred:
                matched_gold.add(i)
                matched_pred.add(j)
        c["matched"] = len(matched_gold)
    else:
        raise ValueError("Unknown span protocol")
    return c


def span_report(c, protocol):
    r = dict(gold=c["gold"], predicted=c["predicted"],
             mean_best_gold_iou=ratio(c["best_gold_iou_sum"], c["gold"]))
    if protocol == "llmtrace":
        m = c["good"] + c["poor"]
        r.update({k: c[k] for k in ("good", "poor", "fp", "fn", "over", "under")})
        r.update(precision=ratio(m, m + c["fp"]), recall=ratio(m, m + c["fn"]),
                 f1=ratio(2*m, 2*m + c["fp"] + c["fn"]))
    elif protocol == "damasha":
        for t in (.3, .5, .7, .9):
            p, g = c["pred", t], c["gold", t]
            denom = p*c["gold"] + g*c["predicted"]
            r[t] = dict(segprec=ratio(p, c["predicted"]), sbda=ratio(g, c["gold"]),
                        f1=ratio(2*p*g, denom) if denom else (0.0 if c["gold"] or c["predicted"] else None))
    else:
        r.update(precision=ratio(c["matched"], c["predicted"]), recall=ratio(c["matched"], c["gold"]),
                 f1=ratio(2*c["matched"], c["gold"] + c["predicted"]))
    return r


def damasha_spans(gold_tokens, predicted_tokens):
    g, p = np.asarray(gold_tokens), np.asarray(predicted_tokens)
    if g.ndim != 1 or g.shape != p.shape or not np.isin(g, [0, 1]).all() or not np.isin(p, [0, 1]).all():
        raise ValueError("Expected equally sized binary token label vectors")
    return span_report(span_counts(list(spans(g)), list(spans(p)), "damasha"), "damasha")


def char_report(c):
    tp, fp, ai, human = (c[k] for k in ("tp", "fp", "ai", "human"))
    return dict(tp=tp, fp=fp, ai=ai, human=human, precision=ratio(tp, tp + fp),
                recall=ratio(tp, ai), f1=ratio(2*tp, ai + tp + fp),
                human_fpr=ratio(fp, human), iou=ratio(tp, ai + fp))


def document_input(row):
    text = row["text"]
    v = vector(row["scores"], str(row["doc_id"]))
    if not isinstance(text, str) or len(text) != len(v):
        raise ValueError("One score per original character required")
    return v, checked_intervals(row["ai_char_intervals"], len(text))


def check_alpha(alpha):
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")


def evaluate(calibration, documents, char_threshold, aggregation="max", top_k=5,
             protocol="generic", alphas=(.01, .05)):
    """Micro counts across documents. Both conditional and end-to-end denominators are returned."""
    if protocol not in ("llmtrace", "damasha", "generic") or not math.isfinite(char_threshold):
        raise ValueError("Check protocol and character threshold")
    seen = set()
    cal = []
    for row in calibration:
        v, gold = document_input(row)
        if gold or row["doc_id"] in seen:
            raise ValueError("Calibration needs distinct pure-human documents")
        seen.add(row["doc_id"])
        cal.append(aggregate(v, aggregation, top_k))
    cuts = {}
    for a in alphas:
        check_alpha(a)
        cuts[a] = conformal(cal, a)
    counts = {a: {k: Counter() for k in ("alarm", "all", "selected", "span", "span_mixed", "fp", "fp_ns")} for a in cuts}
    totals = Counter()
    for row in documents:
        if row["doc_id"] in seen:
            raise ValueError("Repeated evaluation ID or overlap with calibration")
        seen.add(row["doc_id"])
        v, gold = document_input(row)
        ai = np.zeros(len(v), dtype=bool)
        for left, right in gold:
            ai[left:right] = True
        ai_len = int(ai.sum())
        score = aggregate(v, aggregation, top_k)
        ns = np.fromiter((not ch.isspace() for ch in row["text"]), dtype=bool, count=len(v))
        # Sentence separators may be outside every gold span even in an all-AI document.
        content_ai = ai[ns] if ns.any() else ai
        kind = "ai" if content_ai.all() else ("mixed" if content_ai.any() else "human")
        totals[kind] += 1
        if protocol == "damasha":
            offsets = checked_intervals(row["token_offsets"], len(v))
            if not offsets:
                raise ValueError("DAMASHA requires native content token offsets")
            starts = np.array([a for a, _ in offsets], dtype=int)
        for a, cut in cuts.items():
            if cut is None:
                continue
            c = counts[a]
            alarm = score > cut
            high = v > char_threshold if alarm else np.zeros_like(ai)
            cc = Counter(ai=ai_len, human=len(v)-ai_len, tp=int((ai & high).sum()), fp=int((~ai & high).sum()))
            c["all"].update(cc)
            if alarm:
                c["alarm"][kind] += 1
                c["selected"].update(cc)
                c["fp"].update(fp_components(ai, high))
                c["fp_ns"].update(fp_components(ai[ns], high[ns]))
            if protocol == "damasha":
                c["span"].update(span_counts(list(spans(ai[starts])), list(spans(high[starts])), protocol))
            else:
                stats = span_counts(gold, list(spans(high)), protocol)
                c["span"].update(stats)
                if kind == "mixed" and protocol == "llmtrace":
                    c["span_mixed"].update(stats)
    results = {}
    for a, cut in cuts.items():
        r = dict(alpha=a, threshold=cut, calibration_documents=len(cal), documents=dict(totals),
                 status="insufficient_calibration" if cut is None else "ok")
        if cut is not None:
            c = counts[a]
            r.update(alarm_counts={k: c["alarm"][k] for k in ("human", "mixed", "ai")},
                     alarm_rate={k: ratio(c["alarm"][k], totals[k]) for k in ("human", "mixed", "ai")},
                     characters_end_to_end=char_report(c["all"]), characters_in_alarms=char_report(c["selected"]),
                     spans=span_report(c["span"], protocol), fp_all_characters=fp_report(c["fp"]),
                     fp_nonspace=fp_report(c["fp_ns"]))
            if protocol == "llmtrace":
                r["spans_mixed"] = span_report(c["span_mixed"], protocol)
        results[a] = r
    return results


# Per-document adaptation of analyse() in ../小论文选题/检出限验证/lod_validate.py.
def sentence_workpoint(human_calibration_scores, documents, alpha):
    """documents: (doc_id, sentence_scores, labels). 1 generated, 0 human, None omitted from classes.
    All sentences count toward n. Linear empirical quantile and strict comparison follow lod_validate.
    """
    check_alpha(alpha)
    ref = vector(human_calibration_scores, "pure-human calibration sentences")
    rows, cuts, pos, neg = {}, {}, [], []
    hits = 0
    for doc_id, scores, labels in documents:
        v = vector(scores, doc_id)
        n = len(v)
        if doc_id in rows or len(labels) != n or any(y not in (0, 1, None) for y in labels):
            raise ValueError("Sentence IDs/labels do not align")
        if n not in cuts:
            cuts[n] = float(np.quantile(ref, 1 - alpha/n))
        cut = cuts[n]
        ys = np.asarray(labels, dtype=object)
        generated = v[ys == 1]
        pos.extend(generated)
        neg.extend(v[ys == 0])
        found = int((generated > cut).sum())
        hits += found
        rows[doc_id] = dict(n=n, alpha_over_n=alpha/n, threshold=cut, generated=len(generated),
                            detected=found, tpr=ratio(found, len(generated)))
    return dict(documents=rows, detected=hits, generated=len(pos), tpr=ratio(hits, len(pos)),
                auroc=auroc(pos, neg))


# Pairwise form of the Spearman comparisons in ../小论文选题/检出限验证/lod_validate.py, main().
def recall_correlations(rows):
    """One aligned (end_to_end_recall, sentence_auroc, sentence_tpr_at_alpha_over_n) per method/corpus/alpha."""
    rows = list(rows)
    out = {}
    for j, name in ((1, "auroc"), (2, "tpr_at_alpha_over_n")):
        pairs = [(r[0], r[j]) for r in rows if all(x is not None and np.isfinite(x) for x in (r[0], r[j]))]
        rho = None
        if len({x for x, _ in pairs}) > 1 and len({y for _, y in pairs}) > 1:
            rho = float(spearmanr(*zip(*pairs)).correlation)
        out[name] = dict(n=len(pairs), rho=rho)
    return out

