"""The publisher's Git LFS objects, identified by their complete SHA-256 values."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
import re
import requests
from equisymbol import number_places as g
from research.reading_quantities import data as old
from . import study as s
from .study import c

BASE = "https://media.githubusercontent.com/media/yangzhch6/UnbiasedMWP/28d495815776a30c60bbd14785f9514832061bb4/data/"
ORIGINALS = {
    "Math23K/original/math23k_train.json": (
        8357959,
        "1d39158aa46dbe6a84b06c5e81dc42bf67435ec7acd93f579202fc318b189322",
    ),
    "UnbiasedMWP/ano_data.json": (
        10253052,
        "5e2697c5c12795ac84d15c9ce26e216a1ed8e756b62366f8e73ff6101c93806e",
    ),
}


def sources():
    out = {}
    for path, (n, pin) in ORIGINALS.items():
        local = s.W / path.split("/")[-1]
        if not local.exists():
            r = requests.get(BASE + path, timeout=(10, 90))
            r.raise_for_status()
            assert len(r.content) == n and c.digest(r.content) == pin
            c.install(local, lambda f: f.write(r.content))
        assert c.check(local, pin).stat().st_size == n
        out[local.name] = dict(size=n, sha256=pin, url=BASE + path)
    return out


def fixed():
    """Read the original Math23K format, one seven-line object at a time."""
    with (s.W / "math23k_train.json").open("rb") as f:
        while row := f.readline():
            yield json.loads(row + b"".join(f.readline() for _ in range(6)))


def seen():
    keys = (set(), set(), set())
    for p in (old.TRAIN, old.HELD):
        with p.open("rb") as f:
            for r in f:
                words = json.loads(r)["original_text"]
                exact, pattern = old.patterns(words)
                keys[0].add(exact)
                keys[1].add(pattern)
                parts = old.split(words)
                if parts:
                    keys[2].add(old.patterns(parts[0])[0])
    return keys


def math(keys):
    reasons = Counter()
    kept = []
    taken = set()
    for index, row in enumerate(fixed()):
        extra = set()
        z = old.select(row, None, (keys, extra), index)
        if isinstance(z, str):
            reasons[z] += 1
            continue
        item, points, t = z
        exact, context = old.patterns(item["passage"])
        if exact in keys[2]:
            reasons["reused_context"] += 1
            continue
        if item["key"] in taken:
            reasons["duplicate_pattern"] += 1
            continue
        taken.add(item["key"])
        item.update(group=context.hex(), collection="Math23K")
        kept.append((item, points, t))
    n = index + 1
    assert n == len(kept) + sum(reasons.values())
    for r in fixed():
        text = r["original_text"]
        word, pattern = old.patterns(text)
        keys[0].add(word)
        keys[1].add(pattern)
        parts = old.split(text)
        if parts:
            keys[2].add(old.patterns(parts[0])[0])
    per = {
        label: len({r["group"] for r, _, t in kept if k == t[0]})
        for k, label in [(g.GAP, "difference"), (g.TOTAL, "sum")]
    }
    return kept, dict(
        n=n,
        retained=len(kept),
        excluded=dict(reasons),
        patterns=len({r["group"] for r, _, _ in kept}),
        patterns_by_operation=per,
        items=dict(Counter(g.NAMES[t[0]] for _, _, t in kept)),
    )


def equation(raw, points):
    values = [v.value for v in points]
    token = old.SPACE.sub("", raw)
    single = re.fullmatch(r"x=(" + old.VALUE + r")", token)
    if single:
        y = g.number(single[1])
        return (g.READ, y, y, y) if y in values else "missing_quantity"
    m = old.PROGRAM.fullmatch(token)
    if not m:
        return "outside_expression"
    x, z = g.number(m[1]), g.number(m[3])
    kind = g.TOTAL if m[2] == "+" else g.GAP
    y = x + z if kind == g.TOTAL else x - z
    if y < 0:
        return "negative"
    if x not in values or z not in values or (x == z and values.count(x) < 2):
        return "missing_quantities"
    return kind, min(x, z), max(x, z), y


def variant(row, keys, index):
    p, q = row["context"], row["question"]
    if p + q != row["original_text"]:
        return "wording"
    if (
        not p.strip()
        or not q.strip()
        or len(p + q) > 960
        or len(q) > 256
        or any(c.isspace() and c != " " for c in p + q)
    ):
        return "layout"
    values = list(g.scan(g.spelling(p)))[: g.MAXIMUM]
    t = equation(row["output_original"], values)
    if isinstance(t, str):
        return t
    exact, pattern = old.patterns(p + q)
    page, group = old.patterns(p)
    if exact in keys[0]:
        return "whole_problem"
    if pattern in keys[1]:
        return "repeated_pattern"
    if page in keys[2]:
        return "same_page"
    record = dict(
        passage=p,
        question=q,
        id=str(row["id"]),
        key=pattern.hex(),
        index=index,
        group=group.hex(),
        collection="UnbiasedMWP",
        language="zh",
    )
    return record, values, t


def priority(ka, kb):
    if {ka, kb} == {g.GAP, g.TOTAL}:
        return 0
    if (ka == g.READ) != (kb == g.READ):
        return 1
    return 2


def choose(entries):
    matches = []
    for a, b in combinations(entries, 2):
        if (
            old.normalize(a[0]["question"]) == old.normalize(b[0]["question"])
            or a[2][3] == b[2][3]
        ):
            continue
        matches.append((priority(a[2][0], b[2][0]), a[0]["index"], b[0]["index"], a, b))
    if matches:
        return min(matches, key=lambda v: v[:3])[3:]
    return None


def variations(keys):
    blocks = defaultdict(list)
    excluded = Counter()
    with (s.W / "ano_data.json").open("rb") as f:
        rows = json.load(f)
    for i, r in enumerate(rows):
        z = variant(r, keys, i)
        if isinstance(z, str):
            excluded[z] += 1
        else:
            blocks[z[0]["passage"]].append(z)
    patterns = {}
    eligible = 0
    for options in blocks.values():
        pair = choose(options)
        if pair is not None:
            eligible += 1
            key = pair[0][0]["group"]
            patterns.setdefault(key, pair)

    def rank(key):
        return sha256(("variable-questions/" + key).encode()).hexdigest()

    pairs = [patterns[k] for k in sorted(patterns, key=rank)[:384]]
    assert sum(excluded.values()) + sum(map(len, blocks.values())) == len(rows)
    return pairs, dict(
        n=len(rows),
        excluded=dict(excluded),
        retained=sum(map(len, blocks.values())),
        contexts=len(blocks),
        eligible=eligible,
        patterns=len(patterns),
        selected=len(pairs),
        kinds=dict(Counter(pair_type(a[2][0], b[2][0]) for a, b in pairs)),
    )


def pair_type(a, b):
    n = int(a == g.READ) + int(b == g.READ)
    return ("calculation", "mixed", "retrieval")[n]


def pool():
    old.files()
    sources()
    prior = seen()
    exercises, counts = math(prior)
    questions, other = variations(prior)
    return exercises, questions, dict(transfer=counts, switch=other)
