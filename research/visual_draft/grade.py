"""Post-generation join and paired comparison by the language on the two screens."""

from collections import Counter
import sys
import numpy as np
from rapidfuzz.distance import Levenshtein
from research.unread_print import grade as previous
from research.reading_switch import grade as metric
from . import seal, study as s
from .study import c

READERS = ("general", "switch")
PAIRS = (
    ("8b/switch", "8b/general"),
    ("8b/switch", "2b/switch"),
    ("8b/general", "2b/general"),
)
MAIN = tuple(
    (size + "/" + a, size + "/" + b)
    for size in ("2b", "8b")
    for a, b in (
        ("both", "general"),
        ("both", "displaced"),
        ("marks", "general"),
        ("both", "switch"),
        ("marks", "both"),
    )
)


def inputs(pin):
    closing = s.read("closure", pin)
    large, items = seal.open_run(closing["release"])
    assert closing["ink"]["frames"] + closing["ink"].get("missing", 0) == len(items)
    assert all(
        closing["replies"][k]["responses"] == v[0]["n"] for k, v in large.items()
    )
    drafts = {(r["index"], r["field"]): r for r in items}
    doc, rows, saved = previous.closure(s.PRIOR)
    refs = previous.labels(doc, rows)
    labels = {
        row["id"]: row for row in c.consume(s.up.WORK / s.up.WORDS, doc["questions"])
    }
    by = {
        (i, "2b/" + arm): saved[i, "original", arm]
        for i in range(len(rows))
        for arm in READERS
    }
    for size, (release, answers) in large.items():
        for reply in answers:
            index, arm = reply["index"], size + "/" + reply["method"]
            assert (index, arm) not in by
            by[index, arm] = reply
    return drafts, rows, refs, labels, by


def signal(x, text):
    got = x["draft"]
    value = got["text"] if got else ""
    a = metric.normal(text)
    b = metric.normal(value)
    return dict(
        length=len(text),
        exact=int(value == text),
        edits=Levenshtein.distance(value, text),
        normal_length=len(a),
        normal_edits=Levenshtein.distance(a, b),
        normal_exact=int(a == b),
        seen=int(bool(got)),
        ns=x["ns"],
        unknown=0 if not got else got["proposal"]["unidentified"],
    )


def assess(pin):
    drafts, rows, refs, labels, by = inputs(pin)
    table = []
    for i, (row, target) in enumerate(zip(rows, refs, strict=True)):
        camera = {}
        arms = {}
        if row["screen"]:
            printed = labels[row["id"]]
            camera["q"] = signal(drafts[i, "q"], printed["questions"][0])
            camera["page"] = signal(drafts[i, "page"], printed["passage"])
        for size in ("2b", "8b"):
            for arm in READERS + (s.TYPES if row["screen"] else ()):
                name = size + "/" + arm
                raw = by[i, name]
                cost = 0
                if arm in s.TYPES:
                    j = raw["draft_page"]
                    cost = drafts[i, "q"]["ns"] + drafts[j, "page"]["ns"]
                one = metric.credit(raw, target)
                arms[name] = dict(
                    **one, total_ns=one["ns"] + cost, decision=raw["decision"]
                )
        table.append(
            dict(
                index=i,
                group=row["group"],
                screen=row["screen"],
                dark=row.get("dark_ink"),
                camera=camera,
                arms=arms,
            )
        )
    return table


def subset(table):
    yield "all", table
    for language in ("en", "zh"):
        yield (
            language,
            [x for x in table if x["screen"] and x["group"].startswith(language + "-")],
        )
    yield "images", [x for x in table if not x["screen"]]
    for group in sorted({x["group"] for x in table}):
        yield group, [x for x in table if x["group"] == group]


def diffs(rows, keys):
    rng = np.random.default_rng(s.SEED)
    gaps = np.array(
        [
            [x["arms"][a]["exact"] - x["arms"][b]["exact"] for a, b in keys]
            for x in rows
        ],
        dtype=np.int64,
    )
    results = np.zeros((10000, len(keys)), dtype=np.int64)
    order = sorted({x["group"] for x in rows})
    for k in order:
        part = gaps[[x["group"] == k for x in rows]]
        idx = rng.integers(len(part), size=(10000, len(part)))
        for j in range(len(keys)):
            results[:, j] += part[:, j][idx].sum(axis=1)
    limits = np.quantile(results / len(rows), [0.025, 0.975], axis=0)
    return {
        a + "-" + b: dict(
            gains=int((gaps[:, i] > 0).sum()),
            losses=int((gaps[:, i] < 0).sum()),
            change=float(gaps[:, i].mean()),
            ci=limits[:, i].tolist(),
        )
        for i, (a, b) in enumerate(keys)
    }


def collect(rows):
    n = len(rows)
    channels = sorted(set.intersection(*(set(row["arms"]) for row in rows)))
    per = {}
    for name in channels:
        vals = [r["arms"][name] for r in rows]
        per[name] = dict(
            {
                k: sum(v[k] for v in vals)
                for k in ("exact", "available", "native", "ns", "total_ns")
            },
            similarity=sum(v["similarity"] for v in vals) / n,
            stop=Counter(v["stop"] for v in vals),
            decision=Counter(v["decision"] for v in vals),
        )
    screens = all(x["screen"] for x in rows)
    report = dict(
        n=n, readers=per, pairs=diffs(rows, PAIRS + (MAIN if screens else ()))
    )
    if screens:
        report["camera"] = {
            key: dict(sum((Counter(x["camera"][key]) for x in rows), Counter()))
            for key in ("page", "q")
        }
        report["qualified"] = {}
        for name in ("2b", "8b"):
            label = name + "/general"
            faster = per[name + "/marks"]["total_ns"] < per[label]["total_ns"]
            report["qualified"][name] = dict(
                both=all(
                    report["pairs"][name + "/both-" + name + "/" + k]["ci"][0] > 0
                    for k in ("general", "displaced")
                ),
                marks=report["pairs"][name + "/marks-" + label]["ci"][0] >= -0.02
                and faster,
            )
    return report


def main(pin):
    t, b = s.begin(
        "result",
        s.file("closure"),
        s.ROOT / "grade.py",
        s.up.ROOT / "grade.py",
        "research/reading_switch/grade.py",
        c.check(s.up.file("seal"), s.PRIOR),
        c.check(s.up.file("check"), s.OLD),
    )
    table = assess(pin)
    stats = {k: collect(v) for k, v in subset(table)}
    assert (stats["en"]["n"], stats["zh"]["n"]) == (188, 44)
    assert [stats["all"]["readers"]["2b/" + k]["exact"] for k in READERS] == [224, 245]
    s.end(
        "result",
        t,
        b,
        closure=pin,
        records=c.rows(s.BASE / "scores.jsonl.gz", table),
        groups=stats,
        draws=10000,
        seed=s.SEED,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
