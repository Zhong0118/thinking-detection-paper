import numpy as np
import pytest

from eval_b import (aggregate, damasha_spans, evaluate, recall_correlations,
                    sentence_workpoint, span_counts, span_report)


def doc(i, text, v, gold=(), **extras):
    return dict(doc_id=str(i), text=text, scores=v, ai_char_intervals=gold, **extras)


def humans(n):
    return [doc(f"cal-{i}", "a", [i/100]) for i in range(n)]


@pytest.mark.parametrize("method,k,expected", [("max", 1, 8), ("mean", 1, 4),
                         ("top_k", 2, 5.5), ("top_k", 8, 4), (np.median, 1, 3)])
def test_document_aggregation(method, k, expected):
    assert aggregate(np.array([1, 3, 8]), method, k) == expected


def test_two_document_workpoints_strict_ties_and_gating():
    docs = [doc("h", "a", [.98]), doc("m", "xy", [1., .8], [(0, 1)]),
            doc("a", "z", [.97], [(0, 1)]), doc("m2", "pq", [.75, .1], [(0, 1)])]
    r = evaluate(humans(99), docs, .7)
    # 99 sorted scores 0.00..0.98. The 99th and 95th order statistics are .98 and .94.
    assert r[.01]["threshold"] == .98 and r[.05]["threshold"] == .94
    assert r[.01]["alarm_rate"] == {"human": 0, "ai": 0, "mixed": .5}
    assert r[.05]["alarm_rate"] == {"human": 1, "ai": 1, "mixed": .5}
    c = r[.01]["characters_end_to_end"]
    assert (c["tp"], c["fp"], c["ai"], c["human"]) == (1, 1, 3, 3)
    assert (c["precision"], c["recall"], c["f1"], c["human_fpr"], c["iou"]) == (.5, 1/3, .4, 1/3, .25)
    cond = r[.01]["characters_in_alarms"]
    assert (cond["recall"], cond["f1"], cond["human_fpr"]) == (1, 2/3, 1)
    # The unalarmed mixed document has one AI character despite a score above the highlight cutoff.
    assert r[.01]["spans"]["gold"] == 3


def test_insufficient_and_held_out_calibration():
    r = evaluate(humans(19), [], .5)
    assert r[.01]["threshold"] is None and r[.01]["status"] == "insufficient_calibration"
    assert r[.05]["threshold"] == .18 and r[.05]["alarm_rate"]["ai"] is None
    with pytest.raises(ValueError, match="overlap"):
        evaluate(humans(19), [doc("cal-0", "a", [.5])], .5)
    with pytest.raises(ValueError, match="pure-human"):
        evaluate([doc("x", "a", [1], [(0, 1)])], [], .5)


def test_errors_with_holes_whitespace_and_isolated_spans():
    # All 0..6 highlighted, gold at 1 and 4. Final highlighted character 8 is isolated.
    r = evaluate(humans(19), [doc("x", "ab cdefgh", [1]*7 + [0, 1], [(1, 2), (4, 5)])], .5)[.05]
    assert r["fp_all_characters"] == dict(overlapping_span=5, isolated_span=1, edge=3, inside=2)
    assert r["fp_nonspace"] == dict(overlapping_span=4, isolated_span=1, edge=3, inside=1)
    assert r["characters_end_to_end"]["fp"] == 6


def test_whitespace_only_gaps_do_not_change_document_authorship():
    d = doc("ai", "甲 乙", [1, 0, 1], [(0, 1), (2, 3)])
    r = evaluate(humans(19), [d], .5)[.05]
    assert r["documents"] == {"ai": 1}
    assert r["characters_end_to_end"]["ai"] == 2


def test_llmtrace_official_overlap_graph_and_iou():
    gold = [(0, 5), (6, 10), (12, 16), (18, 20)]
    # One good, one poor, one over-segmented, one missing and one isolated false span.
    pred = [(1, 5), (6, 8), (12, 13), (14, 16), (21, 22)]
    s = span_report(span_counts(gold, pred, "llmtrace"), "llmtrace")
    assert (s["good"], s["poor"], s["over"], s["under"], s["fp"], s["fn"]) == (1, 1, 1, 0, 1, 1)
    assert (s["precision"], s["recall"], s["f1"]) == (2/3, 2/3, 2/3)
    assert s["mean_best_gold_iou"] == pytest.approx((.8+.5+.5+0)/4)
    merge = span_report(span_counts([(0, 1), (2, 3)], [(0, 3)], "llmtrace"), "llmtrace")
    assert merge["under"] == 1 and merge["f1"] is None


def test_damasha_native_tokens_multiple_matches():
    # One length-5 gold span, two length-2 predictions. Both IoUs are 2/5.
    r = damasha_spans([1]*5, [1, 1, 0, 1, 1])
    assert r[.3] == dict(segprec=1, sbda=1, f1=1)
    assert r[.5] == dict(segprec=0, sbda=0, f1=0)
    assert r["mean_best_gold_iou"] == .4
    assert damasha_spans([1, 1], [1, 0])[.5]["f1"] == 1


def test_damasha_character_input_uses_token_coordinates():
    d = doc("x", "abcd x", [1, 1, 1, 1, 0, 0], [(0, 6)], token_offsets=[(0, 4), (5, 6)])
    s = evaluate(humans(19), [d], .5, protocol="damasha")[.05]["spans"]
    assert s[.5]["f1"] == 1 and s[.7]["f1"] == 0 and s["mean_best_gold_iou"] == .5


def test_generic_span_matching_and_empty_union():
    s = span_report(span_counts([(0, 4), (6, 8)], [(0, 3), (8, 9)], "generic"), "generic")
    assert (s["f1"], s["mean_best_gold_iou"]) == (.5, .375)
    assert span_report(span_counts([], [], "generic"), "generic")["f1"] is None


def test_alpha_over_actual_document_length_auroc_and_ties():
    # 0..100 calibrators give exact linear quantiles; the second document has n=4.
    docs = [("a", [94], [1]), ("b", [94, 95, 80, 94], [1, 0, None, 0])]
    r = sentence_workpoint(range(101), docs, .10)
    assert r["documents"]["a"]["alpha_over_n"] == .10 and r["documents"]["a"]["threshold"] == 90
    assert r["documents"]["b"]["alpha_over_n"] == .025 and r["documents"]["b"]["threshold"] == 97.5
    assert r["tpr"] == .5 and r["auroc"] == .25  # 2 ties and 2 losses out of 4 pairs.
    assert sentence_workpoint(range(101), [("c", [95], [1])], .05)["tpr"] == 0


def test_spearman_pairwise_complete_and_constant():
    results = recall_correlations([(.2, .8, .1), (.5, .7, .3), (.9, .3, .7), (.8, None, None)])
    assert results["auroc"] == {"n": 3, "rho": -1}
    assert results["tpr_at_alpha_over_n"] == {"n": 3, "rho": 1}
    assert recall_correlations([(1, .2, .1), (1, .4, .3)])["auroc"]["rho"] is None


@pytest.mark.parametrize("scores,spans", [([1, 1], [(0, 3)]), ([1, 1], [(2, 1)]),
                         ([1, np.nan], []), ([1], []), ([1, 1], [(0, 2), (1, 2)])])
def test_invalid_inputs(scores, spans):
    with pytest.raises(ValueError):
        evaluate(humans(19), [doc("x", "ab", scores, spans)], .5)



def test_llmtrace_mixed_scope_excludes_pure_ai_docs():
    docs = [doc("ai", "ab", [1, 1], [(0, 2)]), doc("m", "ab", [0, 0], [(0, 1)])]
    r = evaluate(humans(19), docs, .5, protocol="llmtrace")[.05]
    assert r["spans"]["f1"] == 2/3
    assert r["spans_mixed"]["fn"] == 1 and r["spans_mixed"]["f1"] == 0
