import hashlib
import re


SUFFIX = ("Write about 400 words in plain prose paragraphs. Do not use headings, "
          "bullet points, numbered lists, bold text, or any other Markdown formatting.")
MASTER_SEED = 20261207


def seed_for(*parts):
    key = "|".join(map(str, (MASTER_SEED, *parts))).encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big") % (2**31 - 1)


def clean(text):
    value = re.sub(r"(?m)^[ \t]*#{1,6}[ \t]+", "", text)
    value = re.sub(r"(?m)^[ \t]*(?:[-*•]|[0-9]+[.)])[ \t]+", "", value)
    value = value.replace("**", "").replace("__", "")
    value = re.sub(r"\*(?=\S)([^*]*?\S)\*", r"\1", value)
    value = re.sub(r"(\r?\n)(\r?\n)(?:\r?\n)+", r"\1\2", value).strip()
    removed = (len(text) - len(value)) / len(text) if text else 0.0
    return value, removed


def window(cleaned, n):
    if n is None:
        return cleaned
    for i, match in enumerate(re.finditer(r"\S+", cleaned), start=1):
        if i == n:
            return cleaned[:match.end()]
    return None


def repetition(text, n):
    words = text.split()
    count = len(words) - n + 1
    if count <= 0:
        return 0.0
    grams = zip(*(words[i:] for i in range(n)))
    return (count - len(set(grams))) / count

TRACES = {
    "punctuation": re.compile(r"\w [.,!?;:](?=\s|$)"),
    "contraction": re.compile(r"\w (?:n't|'s|'re|'ve|'ll|'m|'d)\b"),
    "placeholder": re.compile(r"URL_\d+"),
    "wikitext": re.compile(r"@[-,.]@"),
}


def detokenize(text, moses):
    value = moses.detokenize(text.split())
    return re.sub(r"(?<=\w)\s+(n't|'s|'re|'ve|'ll|'m|'d)\b", r"\1", value)


def trace_counts(rows, names):
    return {name: sum(bool(TRACES[name].search(t)) for t in rows) for name in names}

HOLES = {
    "punctuation": TRACES["punctuation"],
    "multiple_spaces": re.compile(r"\w {2,}\w"),
    "empty_parenthesis": re.compile(r"\(\s*[,;:)]"),
}


def has_hole(text):
    return any(pattern.search(text) for pattern in HOLES.values())
