"""How often a reader that could choose the perfect paragraph could quote a reply."""

from base64 import b64decode
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import os
import sys

from research.reading_on import origin, study as o
from research.reading_on.study import c

A = c.BASE / "reading-scope"
W = c.HOME / "reading-scope"
R = Path("research/reading_scope")
PROTOCOL = "61abd949febf10ba3811a1aa4152107e42d64654bf21e37b2bfa8013ea154e48"
SOURCES = "ccd9cfd7bffe01673598554953bef02736edd26d4454d5f81afe3ecfe61f23b4"
AUDIT = "6e37fefa773086e5416326082328aecba489afe3fd93d8468bf0adb30c838be0"
LEVELS = ("chosen", "initial", "all", "paragraphs")


class Shapes:
    """Intern actual painted cells bijectively. Local handles do not denote text."""

    def __init__(self):
        self.registry = {}

    @lru_cache(maxsize=32768)
    def code(self, x):
        try:
            key = origin.bitmap(x)
        except ValueError:
            return "\0"
        return self.registry.setdefault(key, chr(len(self.registry) + 1))

    def ink(self, raw):
        return "".join(self.code(x) for x in raw)

    def labels(self, raw):
        return "".join(
            self.registry.setdefault(x, chr(len(self.registry) + 1))
            for x in origin.frames(raw)
        )


def cuts(strip):
    for offset in range(0, len(strip), 160):
        piece = strip[offset : offset + 224]
        if len(piece) < 12:
            break
        yield (offset, piece)
        if offset + 224 >= len(strip):
            break


def windows(documents, eye, initial):
    for d, doc in enumerate(documents):
        for j, v in enumerate(doc["paragraphs"]):
            if initial and j >= 12:
                break
            line = eye.ink(v[:1024] if initial else v)
            for start, p in cuts(line):
                yield d, j, start, p


def measures(rows, q, ys):
    seen = [set(v) - {"\0"} for v in rows]
    combined = set(q).union(*seen)
    missing = [set(v) - set(q) for v in ys]
    runs = [any(y in v for v in rows) for y in ys]
    either = [hit or y in q for y, hit in zip(ys, runs, strict=True)]
    one = [any(need <= view for view in seen) for need in missing]
    pile = [need <= combined for need in missing]
    return {
        name + "_" + kind: int(join(values))
        for name, values in zip(
            ("span", "either", "one", "pile"), (runs, either, one, pile), strict=True
        )
        for kind, join in (("first", lambda v: v[0]), ("any", any))
    }


def independent(rows, q, y):
    """Check first-answer occurrences by enumerating starts and matching identities.
    Integer masks give an independent check of the two kinds of support.
    """
    assign = {k: 1 << i for i, k in enumerate(set(y))}
    full = (1 << len(assign)) - 1

    def mask(line):
        z = 0
        for x in line:
            z |= assign.get(x, 0)
        return z

    def has(line):
        return any(
            x == y[0]
            and len(line) >= i + len(y)
            and all(line[i + j] == k for j, k in enumerate(y))
            for i, x in enumerate(line)
        )

    seen = set(map(mask, rows))
    single = mask(q)
    pile = single
    for value in seen:
        pile |= value
    span = any(has(v) for v in rows)
    return dict(
        span_first=int(span),
        either_first=int(span or has(q)),
        one_first=int(any(v | single == full for v in seen)),
        pile_first=int(pile == full),
    )


def count(eye, key, datum, x, y):
    q = datum["question"].strip()
    meta = y["metadata"]
    assert meta["id"] == origin.identity(meta["member"], datum)
    assert x["panel"] == y["panel"] and x["i"] == y["i"]
    assert origin.paint(q) == b64decode(x["q"], validate=True)
    p, d, k, start = origin.retrieve(q, datum["documents"])
    assert origin.paint(p) == b64decode(x["p"], validate=True)
    if "doc" in meta:
        assert (meta["doc"], meta["paragraph"], meta["start"]) == (d, k, start)
    answers = [b64decode(s, validate=True) for s in y["alternatives"]]
    assert origin.references(datum)[0] == answers
    primary = b64decode(y["canonical"], validate=True)
    assert primary in answers
    targets = [eye.labels(u) for u in [primary] + [a for a in answers if a != primary]]
    qmarks = eye.ink(q)
    assert all(v and "\0" not in v for v in targets) and "\0" not in qmarks
    collection = key[0].split("/")[-1].split(".")[0]
    docs = datum["documents"]
    sets = {"chosen": [eye.ink(p)]}
    stats = {
        "n": 1,
        "documents": len(docs),
        "selected": int(bool(docs[d]["is_selected"])),
        "chosen_width": len(p),
        "canonical": len(targets[0]),
        "distinct_answers": len(targets),
    }
    for level in ("initial", "all"):
        raw = list(windows(docs, eye, level == "initial"))
        sets[level] = [z[-1] for z in raw if "\0" not in z[-1]]
        stats[level + "_omitted"] = len(raw) - len(sets[level])
        assert sets["chosen"][0] in sets[level]
    sets["paragraphs"] = [eye.ink(p) for doc in docs for p in doc["paragraphs"]]
    values = {}
    for level, lines in sets.items():
        stats[level + "_count"] = len(lines)
        results = measures(lines, qmarks, targets)
        for item, value in independent(lines, qmarks, targets[0]).items():
            assert results[item] == value
        values[level] = results
    for a, b in zip(LEVELS, LEVELS[1:]):
        for z in values[a]:
            assert values[a][z] <= values[b][z], (z, a, b)
    return dict(
        panel=x["panel"],
        i=x["i"],
        collection=collection,
        stats=stats,
        observations=values,
    )


def analyze(roster):
    eye = Shapes()
    pairs = {
        (y["metadata"]["member"], y["metadata"]["line"]): (x, y)
        for x, y in zip(
            o.content(roster, "sources.gz"),
            o.content(roster, "targets.gz"),
            strict=True,
        )
    }
    assert len(pairs) == 1083
    for member, i, row in origin.raw_dev():
        key = (member, i)
        if key not in pairs:
            continue
        yield count(eye, key, row, *pairs.pop(key))
        if len(pairs) % 200 == 0:
            print("remaining", len(pairs), flush=True)
    assert not pairs


def main(pin):
    tick = c.start()
    assert pin == AUDIT and int(c.cost(tick)["memory.max"]) <= 9 << 30
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") in ("", "-1")
    os.umask(0o077)
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert not W.is_symlink() and not W.stat().st_mode & 0o077
    output = A / "result.json"
    assert not output.exists()
    bindings = c.pins(
        [
            c.check(A / "protocol.md", PROTOCOL),
            R / "count.py",
            R / "__init__.py",
            o.R / "study.py",
            o.R / "origin.py",
            o.path("recount"),
            o.path("roster"),
        ]
    )
    audit = o.read("recount", pin)
    result = o.read("result", audit["result"])
    roster = o.read("roster", SOURCES)
    assert audit["matched"] and result["rows"] == sum(roster["panels"].values())
    c.check(o.DU, roster["archive"])
    fields = list(analyze(roster))
    fields.sort(key=lambda t: (t["panel"], t["i"]))
    groups = defaultdict(lambda: defaultdict(Counter))
    for r in fields:
        for g in (r["panel"], r["panel"] + "/" + r["collection"]):
            groups[g]["stats"].update(r["stats"])
            for level, m in r["observations"].items():
                groups[g][level].update(m)
    decision = None
    for p, d in result["panels"].items():
        assert groups[p]["stats"]["n"] == d["n"]
        assert groups[p]["chosen"]["either_first"] == d["groups"]["category/span"]["n"]
        assert (
            d["n"] - groups[p]["chosen"]["one_first"]
            == d["groups"]["category/new"]["n"]
        )
        print(p, {k: dict(z) for k, z in groups[p].items()}, flush=True)
        if p == "additional":

            def count(name):
                return groups[p][name]["span_first"] - groups[p]["chosen"]["span_first"]

            decision = dict(
                learn=count("all") >= 25,
                weak=count("paragraphs") < 25,
                extra=count("all"),
            )
    files = {"coverage.gz": c.rows(W / "coverage.gz", fields)}
    assert list(c.consume(W / "coverage.gz", files["coverage.gz"])) == fields
    c.verify(bindings)
    sha = c.save(
        output,
        dict(
            stage="result",
            bindings=bindings,
            files=files,
            archive=roster["archive"],
            audit=AUDIT,
            groups=groups,
            decision=decision,
            verified=len(fields),
            cost=c.cost(tick),
        ),
    )
    print("result", sha, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
