"""Count prospective baseline inputs using text/tokenizers only. Never import a detector."""
from collections import Counter
from pathlib import Path
import json
import os
import re
from tokenizers import Tokenizer
from tokenizers.pre_tokenizers import ByteLevel

from fetch_data import ROOT, RELEASES

KNOWN = Path("/data/zhongxu/sparse-authorship-paper/known_location")


def giga_windows(text, tokenizer):
    # Boundaries from known_location/upstream/public_giga.py::windows, using the frozen tokenizer JSON.
    start = count = 0
    while start < len(text):
        offsets = tokenizer.encode(text[start:], add_special_tokens=False).offsets
        count += 1
        if len(offsets) <= 1022:
            break
        used = 1022
        while used > 128 and len(tokenizer.encode(text[start:start+offsets[used-1][1]], add_special_tokens=False).ids) > 1022:
            used -= 1
        if used <= 128 or not offsets[used-128][0]:
            raise ValueError("Cannot advance GigaCheck window")
        start += offsets[used-128][0]
    return count


def dam_windows(text, tokenizer):
    # Same word packing and 64-content-subtoken overlap as known_location/score.py::word_windows.
    words = text.split()
    counts = [0]*len(words)
    if not words:
        return 0
    for idx in tokenizer.encode(words, is_pretokenized=True, add_special_tokens=False).word_ids:
        counts[idx] += 1
    if min(counts) == 0 or max(counts) > 510:
        return None
    a = windows = 0
    while a < len(counts):
        b, used = a, 0
        while b < len(counts) and used + counts[b] <= 510:
            used += counts[b]
            b += 1
        windows += 1
        if b == len(counts):
            break
        lower, a, overlap = a+1, b, 0
        while a > lower and overlap+counts[a-1] <= 64:
            a -= 1
            overlap += counts[a]
    return windows


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.nice(0) < 10:
        raise RuntimeError("Run with CPU isolation")
    giga = Tokenizer.from_file(str(KNOWN/"checkpoints/giga/tokenizer.json"))
    dam = Tokenizer.from_file(str(KNOWN/"configs/roberta/tokenizer.json"))
    dam.pre_tokenizer = ByteLevel(add_prefix_space=True)
    boundary = re.compile(r"""(?<=[.!?])\s+|(?<=[.!?]["'”’])\s+|[\r\n]+""")
    for name, path in (("historical", KNOWN/"inputs.jsonl"),
                       ("LLMTrace", ROOT/"LLMTrace"/RELEASES["LLMTrace"][1]/"test.jsonl")):
        counts = Counter()
        for line in path.open(encoding="utf-8"):
            r = json.loads(line)
            if name == "LLMTrace" and r["lang"] != "eng":
                continue
            text = r["text"]
            n = sum(bool(s.strip()) for s in boundary.split(text))
            counts["documents"] += 1
            counts["giga_windows"] += giga_windows(text, giga)
            dw = dam_windows(text, dam)
            counts["dam_windows"] += dw or 0
            counts["dam_unscorable"] += int(dw is None)
            counts["adaloc_windows"] += max(1, n-2)
        print(name, dict(counts), flush=True)


if __name__ == "__main__":
    main()

