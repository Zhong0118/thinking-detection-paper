import pytest

from prepare_data import Row, Stats, kind, measurements, read_tags, tagged


def test_unicode_roundtrip_without_offset_normalization():
    raw = "人\r\n<AI_Start>é🤖</AI_End> 外"
    text, gold = read_tags(raw)
    assert text == "人\r\né🤖 外" and gold == [(3, 5)]
    assert tagged(text, gold) == raw
    assert kind(text, gold) == "mixed"
    assert kind("one two", [(0, 3), (4, 7)]) == "ai"


@pytest.mark.parametrize("raw", ["<AI_Start>x", "<AI_Start><AI_Start>x</AI_End></AI_End>",
                         "x</AI_End>", "<AI_Start>x</AI_Start>", "<AI_Start></AI_End>"])
def test_unusable_markup_is_reported(raw):
    with pytest.raises(ValueError):
        read_tags(raw)


def test_invalid_row_contributes_no_span_or_mixed_fraction():
    stats = Stats()
    for r in (Row("d", "test", "en", "domain", "model", "1", "a bc", [(2, 4)], "mixed"),
              Row("d", "test", "en", "domain", "model", "2", "x", [(2, 3)], "mixed", error="range")):
        stats.add(r, measurements(r))
    row = stats.record(("d", "test", "en", "domain", "model"))
    assert row["documents"] == 2 and row["mixed"] == 1
    assert row["span_valid_rows"] == row["invalid_rows"] == row["ai_spans_total"] == 1
    assert row["document_chars_p50"] == 4 and row["mixed_ai_char_fraction_p50"] == .5
    assert row["ai_span_chars_p50"] == 2 and row["ai_span_words_p50"] == 1



def test_split_gate_exact_percent_and_systematic():
    from prepare_data import split_gate
    assert split_gate(101, 1, False)
    assert not split_gate(100, 1, False)
    assert not split_gate(1000, 1, True)


def test_lists_drop_bad_rows_but_keep_independent_split(monkeypatch):
    import prepare_data as prep
    rows = []
    for split, n in (("train", 100), ("valid", 101), ("test", 101)):
        for i in range(n):
            rows.append(Row("LLMTrace", split, "en", "d", "m", f"{split}/{i}", "x", [],
                            "human", source=str(i), error="bad" if i == 0 else ""))
    monkeypatch.setattr(prep, "read_rows", lambda *args: iter(rows))
    ids = prep.collect("LLMTrace", None)[4]
    assert len(ids["LLMTrace_dev_en"]) == len(ids["LLMTrace_test_en"]) == 100
    assert "LLMTrace_train_en_human" not in ids
    assert all(not i.endswith("/0") for arr in ids.values() for i in arr)


def test_disjoint_prioritizes_train_then_test_and_counts_source_rows():
    from prepare_data import topic_audit
    topics = {"train": [("t","ru","x")], "valid": [("a","en","x"),("b","en","y"),("c","en","z")],
              "test": [("d","en","x"),("e","en","y"),("f","en","y")]}
    overlap, strict = topic_audit(topics, set("abcdef"))
    assert strict == {"valid":["c"], "test":["e","f"]}
    assert [(r["shared_topics"],r["left_rows"],r["right_rows"]) for r in overlap] == [
        (1,1,1),(1,1,1),(2,2,3),(0,0,0),(0,0,0),(2,2,3)]


def test_opai_calibration_keeps_ratio_only_and_excludes_raw_test(monkeypatch):
    import prepare_data as prep
    rows = [Row("OpAI","test","en","d","g",f"t{i}",str(i),[], "human",
                source=str(i),error="bad" if i==0 else "") for i in range(101)]
    for i, (src, text) in enumerate([("0","new"),("new","0"),("ok","ok")]):
        rows.append(Row("OpAI","dev","en","d","g",f"d{i}",text,[],"human",src,reported_fraction=.5))
    monkeypatch.setattr(prep, "read_rows", lambda *args: iter(rows))
    result = prep.collect("OpAI", None)
    assert len(result[4]["OpAI_test"]) == 100 and "t0" not in result[4]["OpAI_test"]
    assert result[4]["OpAI_calibration_human"] == ["d2"] and len(result[7]) == 3
