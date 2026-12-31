"""Operate only on the published train and validation files of Ape210K."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import os
import re
import unicodedata
import requests

from equisymbol import number_places as g
from research.parallel_reading import sources as original
from . import study as s

VALID = (
    "https://raw.githubusercontent.com/Chenny0808/ape210k/"
    "52c52ebb517fdcd3dc69e908cc45f8bb0a121094/data/valid.ape.json",
    1955771,
    "98baa7ba095f0bd0de5c6aa884d2836a1de2ca3a",
)
TRAIN = original.W / "data/train.ape.json"
HELD = s.W / "valid.ape.json"
VALUE = r"[0-9]{1,10}(?:\.[0-9]{1,6})?"
PROGRAM = re.compile(rf"x=({VALUE})([+-])({VALUE})\Z")
CLAUSE = re.compile(r"[，；．。？！：、,;?!:]|(?<![0-9])\.|\.(?![0-9])")
NUMBERS = re.compile(r"\d+(?:\.\d+)?")
SPACE = re.compile(r"\s+")


def files():
    out = {}
    for path, (url, size, expected) in (
        (TRAIN, original.ORIGINALS["train.ape.json"]),
        (HELD, VALID),
    ):
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            response = requests.get(url, timeout=(10, 120))
            response.raise_for_status()
            tmp = path.with_suffix(".part")
            with tmp.open("xb") as f:
                f.write(response.content)
            original.verified(tmp, size, expected)
            os.link(tmp, path)
            tmp.unlink()
        out[path.name] = dict(
            bytes=size,
            url=url,
            git_blob=expected,
            sha256=original.verified(path, size, expected),
        )
    return out


def normalize(s):
    return SPACE.sub("", unicodedata.normalize("NFKC", s).casefold())


def patterns(text):
    raw = normalize(text)
    skeleton = NUMBERS.sub("#", raw)
    # Preserve one marker for each numeral even between two punctuation marks.
    bare = "".join(c for c in skeleton if c == "#" or unicodedata.category(c)[0] != "P")
    return tuple(sha256(k.encode()).digest() for k in (raw, bare))


def split(text):
    """Last separating mark with actual lexical content on both sides."""
    for match in reversed(list(CLAUSE.finditer(text))):
        i = match.end()
        a, b = text[:i], text[i:]
        if any(x.isalnum() for x in b) and any(x.isalnum() for x in a):
            return a, b
    return None


def annotate(raw):
    m = PROGRAM.fullmatch(SPACE.sub("", raw["equation"]))
    if not m:
        return "other_expression"
    x, op, z = m.groups()
    a, b = g.number(x), g.number(z)
    total = a + b if op == "+" else a - b
    if total < 0 or g.reference(raw["ans"]) != total:
        return "answer_not_exact"
    kind = g.TOTAL if op == "+" else g.GAP
    # Numeric values, including repeated mentions, are sufficient here.
    return kind, min(a, b), max(a, b), total


def options(points, t):
    """All physical addresses giving the result, with the compatible subset."""
    kind, lo, hi, y = t
    branch = g.actions([p.value for p in points])
    right = sum(int((v == y).sum()) for _, v in branch)
    count = Counter(p.value for p in points)
    support = count[lo] * count[hi] if lo != hi else count[lo] * (count[lo] - 1) // 2
    assert 0 < support <= right and kind in (g.TOTAL, g.GAP)
    return right, support


def select(raw, keys, used, ordinal):
    text = raw["original_text"]
    exact, group = patterns(text)
    if keys is not None:
        keys[0].add(exact)
        keys[1].add(group)
    info = annotate(raw)
    if isinstance(info, str):
        return info
    fields = split(text)
    if not fields:
        return "no_clause"
    if (
        "\n" in text
        or "\r" in text
        or "\t" in text
        or len(text) > 960
        or len(fields[1]) > 256
    ):
        return "layout"
    line, question = fields
    points = list(g.scan(g.spelling(line)))[: g.MAXIMUM]
    _, lo, hi, _ = info
    values = [p.value for p in points]
    if lo not in values or hi not in values or lo == hi and values.count(lo) < 2:
        return "missing_mentions"
    if used is not None:
        seen, selected = used
        if exact in seen[0]:
            return "exact_overlap"
        if group in seen[1]:
            return "pattern_overlap"
        if group in selected:
            return "duplicate_pattern"
        selected.add(group)
    return (
        dict(
            id=str(raw["id"]),
            key=group.hex(),
            index=ordinal,
            passage=line,
            question=question,
            collection="Ape210K",
            language="zh",
            sites=[],
            absent=True,
        ),
        points,
        info,
    )


def cohort(path, *, train, seen):
    excluded = Counter()
    kept = []
    flags = Counter()
    taken = set()
    ids = set()
    with Path(path).open("rb") as f:
        for count, line in enumerate(f, 1):
            raw = json.loads(line)
            entry = select(
                raw,
                seen if train else None,
                None if train else (seen, taken),
                count - 1,
            )
            if isinstance(entry, str):
                excluded[entry] += 1
                continue
            r, p, t = entry
            key = (r["passage"], r["question"], t)
            if key in ids:
                assert train
                excluded["duplicate_item"] += 1
                continue
            ids.add(key)
            right, program = options(p, t)
            flags.update(
                {
                    g.NAMES[t[0]]: 1,
                    "extra": int(len(p) > 2),
                    "aliases": int(right > 1),
                    "unfaithful_routes": int(right > program),
                    "multiple_groundings": int(program > 1),
                }
            )
            kept.append(entry)
    assert count == len(kept) + sum(excluded.values())
    counts = dict(
        total=count,
        retained=len(kept),
        removed=dict(excluded),
        properties=dict(flags),
        patterns=len({r["key"] for r, _, _ in kept}),
    )
    return kept, counts


def inventory():
    seen = set(), set()
    training, details = cohort(TRAIN, train=True, seen=seen)
    dev, checks = cohort(HELD, train=False, seen=seen)
    counts = dict(
        train=details,
        validation=checks,
        distinct_training_words=len(seen[0]),
        distinct_training_patterns=len(seen[1]),
    )
    return training, dev, counts
