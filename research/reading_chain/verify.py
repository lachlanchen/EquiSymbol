"""Independently reconstruct answer scores and bootstrap article effects."""

from collections import Counter, defaultdict
from zipfile import ZipFile
import sys
import unicodedata
import numpy as np
from rapidfuzz.distance import Levenshtein
from research.writing_hands import check
from research.stream_camera.seal import Carrier, lexicon
from . import study as s, grade as g, lines, emit as e
from .study import c


def normalized(text):
    return "".join(
        c
        for c in unicodedata.normalize("NFKC", text).casefold()
        if c.isalnum() or c == "\ufffc"
    )


def errors(event, text, z):
    goal = normalized(text)
    if event["stop"] != "complete":
        return len(goal), len(goal)
    glyphs = Carrier.receive(lexicon(), z.read(event["page"]["sha"])).characters
    line = normalized("".join(v if v is not None else "\ufffc" for v in glyphs))
    return Levenshtein.distance(goal, line), len(goal)


def main(pin):
    study = s.read("lines", pin)
    result = s.read("result", study["result"])
    seal = s.read("seal", result["seal"])
    assert seal["verified"] and seal["cpu_matches"] == 2048
    original = s.read("read", seal["read"])
    t, b = s.begin(
        "check",
        s.R / "verify.py",
        s.R / "grade.py",
        s.R / "lines.py",
        s.hx.R / "check.py",
        c.check(s.path("lines"), pin),
        s.path("result"),
    )
    _, p, _ = s.anchor()
    _, docs, refs = g.hx.references(p)
    raw = defaultdict(dict)
    counts = Counter()
    with ZipFile(s.file(original, e.ZIP)) as z:
        for r, grade in zip(
            s.rows(original, e.LOG), s.rows(result, g.LOG), strict=True
        ):
            i = r["position"]
            page = docs[i]
            assert r["id"] == grade["id"] == page["id"] and grade["i"] == i
            mode = r["method"]
            lang = page["key"][:2]
            group = lang
            if r["view"] in e.hx.sheets.STYLES:
                group = (
                    "displaced"
                    if r["displaced"]
                    else ("new" if r["arm"] == "typed" else "stream")
                )
            assert (mode, group, r["view"]) == (
                grade["mode"],
                grade["group"],
                grade["view"],
            )
            target = refs[r["id"]]["targets"]
            pairs = []
            for j, event in enumerate(r["events"]):
                gold = [page["passage"][a:f] for a, f in target[j]]
                hit, f1, ok, leg = check.compare(event, lang, gold)
                out = grade["events"][j]
                assert (hit, f1, ok, leg) == (
                    out["exact"],
                    out["f1"],
                    out["delivered"],
                    out["readable"],
                )
                pairs.append((hit, f1, ok, leg))
                counts["replies"] += 1
            m, n = errors(r["events"][0], docs[r["read"]]["passage"], z)
            assert (m, n) == (grade["edits"], grade["marks"])
            hit, f1, ok, leg = np.mean(pairs, axis=0)
            assert grade["both"] == (hit == 1.0)
            row = raw[group, mode, i]
            assert r["view"] not in row
            row[r["view"]] = [hit, int(hit == 1), f1, ok, leg, -m / n]
            counts["sessions"] += 1
    assert counts["replies"] == 7680
    rng = np.random.Generator(np.random.PCG64(30270130))
    draws = {lang: rng.integers(0, 128, size=(10000, 128)) for lang in ("en", "zh")}
    by_group = {}
    drift = 0.0
    for group, batches in result["summary"].items():
        for arm, v in batches.items():
            cohort = sorted(
                (i, vals)
                for (gp, mode, i), vals in raw.items()
                if gp == group and arm == mode
            )
            a = np.asarray([list(x.values()) for i, x in cohort])
            assert a.shape == (128, 2, 6)
            means = v["all"]["means"]
            expected = [means[k] for k in check.LABELS[:-1]] + [-means["error"]]
            drift = max(drift, float(abs(a.mean((0, 1)) - expected).max()))
            assert int(a[:, :, 0].sum() * 2) == v["all"]["hits"]
            by_group[group, arm] = a.mean(1)
    for group, comparisons in result["changes"].items():
        for label, table in comparisons.items():
            first, r = label.split("-")
            rival = ("displaced", first) if r == "displaced" else (group, r)
            diff = by_group[group, first] - by_group[rival]
            sample = draws["en" if group == "en" else "zh"]
            dist = diff[sample].mean(1)
            for k, name in enumerate(check.LABELS):
                vector = [diff[:, k].mean(), *np.quantile(dist[:, k], [0.025, 0.975])]
                drift = max(drift, float(abs(np.asarray(table[name]) - vector).max()))
                counts["intervals"] += 1
    assert counts["intervals"] == 108
    assert drift < 1e-11
    n = Counter()
    for row in s.rows(study, lines.LOG):
        for mode, ans in row["readings"].items():
            edits = Levenshtein.distance(row["target"], ans)
            assert row["edits"][mode] == edits
            n[row["group"], mode] += edits
            counts["lines"] += 1
    assert counts["lines"] == 2304
    for (kind, mode), value in n.items():
        assert study["summary"][kind]["all"][mode]["edits"] == value
    assert g.decide(result["summary"], result["changes"]) == result["decision"]
    size = sum(p.stat().st_size for p in s.W.glob("*"))
    assert size < 5 << 30
    s.finish(
        "check",
        t,
        b,
        lines=pin,
        result=study["result"],
        counts=dict(counts),
        worst=drift,
        decision=result["decision"],
        study_bytes=size,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
