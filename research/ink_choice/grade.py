"""Answer-blind training and joint model completion precede this repeated-panel grade."""

import sys
from research.reading_switch import study as old, inputs, grade
from research.reading_switch.seal import identity
from . import study as s, seal, emit
from .study import c


def released(pin):
    verified = s.read("seal", pin)
    release = s.read("emit", verified["emission"])
    a, d, blocks = seal.bank(release)
    by, typed = seal.timing(a, d, blocks)
    docs, _ = inputs.locked(s.SOURCE)
    return verified, release, docs, by, typed, blocks


def compare_past(docs, by):
    path = old.file("check")
    cert = old.read("check", s.PAST)
    assert c.sha(path) == s.PAST and cert["verified"] and cert["result"] == s.SCORES
    earlier = old.read("result", s.SCORES)
    stamp = old.read("seal", earlier["seal"])
    # Only the wrapper used outside the model changed between studies.
    raw = c.read(old.file("emit"), stamp["emission"])
    c.verify({k: v for k, v in raw["bindings"].items() if k != "tools/ilm-ask"})
    assert (
        raw["bindings"]["tools/ilm-ask"]
        == "0c12330938023532dc94e903b144b2ca2442fc5dd8002573ed9d8c3c7bc0d559"
    )
    assert raw["source"] == s.SOURCE
    prev = {
        (r["index"], r["method"]): r
        for r in c.consume(old.WORK / old.OUT, raw["files"][old.OUT])
        if r["block"] >= 0
    }
    assert set(prev) == set(by) and len(prev) == 3 * len(docs)
    drift = {
        a: sum(
            identity(r["reply"]) != identity(prev[i, a]["reply"])
            for (i, k), r in by.items()
            if k == a
        )
        for a in old.ARMS[:2]
    }
    return earlier, prev, drift


def totals(table, alternatives):
    results = {}
    for key, take in alternatives.items():
        assert len(table) == len(take)
        result = dict()
        for part in ("all", *old.GROUPS, *sorted({u["group"] for u in table})):
            ids = [
                i
                for i, r in enumerate(table)
                if part in ("all", r["family"], r["group"])
            ]
            n = sum(take[i]["engine"] == "native" for i in ids)
            result[part] = dict(
                n=len(ids),
                native=n,
                exact=sum(take[i]["exact"] for i in ids),
                gains=sum(
                    table[i]["arms"]["switch"]["exact"] > take[i]["exact"] for i in ids
                ),
                losses=sum(
                    table[i]["arms"]["switch"]["exact"] < take[i]["exact"] for i in ids
                ),
            )
        results[key] = result
    return results


def controls(pin, table, targets, by, prev):
    scores = list(c.consume(s.WORK / "controls.jsonl.gz", pin))
    candidates = {a: [] for a in ("layout", "labels", "relative")}
    for i, x in enumerate(scores):
        assert x["index"] == i
        for a, bucket in candidates.items():
            if a == "layout":
                r = prev[i, "switch"]
            else:
                _, k = seal.agent(x[a], by[i, "native"]["reply"], False)
                r = by[i, k]
            bucket.append(
                dict(
                    exact=grade.credit(r, targets[i][0])["exact"],
                    engine=r["reply"]["engine"],
                )
            )
    return totals(table, candidates)


def language(records):
    groups = {}
    for label in ("all", "en", "zh", *sorted({v["group"] for v in records})):
        cases = [
            r
            for r in records
            if label == "all"
            or r["group"] == label
            or r["group"].startswith(label + "-")
        ]
        assert len(cases) == (256 if label == "all" else 128 if len(label) == 2 else 64)
        groups[label] = grade.metrics(cases)
    return groups


def main(pin):
    t, b = s.begin(
        "result",
        s.ROOT / "grade.py",
        s.ROOT / "seal.py",
        old.ROOT / "grade.py",
        old.ROOT / "shift.py",
        *grade.CHECKED,
        c.check(old.file("result"), s.SCORES),
        c.check(old.file("check"), s.PAST),
        c.check(s.file("seal"), pin),
    )
    verified, d, docs, by, typed, blocks = released(pin)
    past, prev, drift = compare_past(docs, by)
    all_docs = docs + emit.typed(docs)
    all_refs = grade.references(all_docs)
    refs = all_refs[: len(docs)]
    rows = grade.evaluate(docs, refs, by)
    direct = grade.evaluate(all_docs[len(docs) :], all_refs[len(docs) :], typed)
    assert len(direct) == 256 and len(rows) == 1056
    hext = c.rows(s.WORK / "photo-scores.jsonl.gz", rows)
    direct_pin = c.rows(s.WORK / "typed-scores.jsonl.gz", direct)
    report = grade.collect(rows, d, verified["photo"], blocks)
    diagnostic = controls(verified["controls"], rows, refs, by, prev)
    assert diagnostic["layout"]["all"]["exact"] == past["all"]["switch"]["exact"]
    report["checks"]["previous"] = (
        report["all"]["switch"]["exact"] > past["all"]["switch"]["exact"]
    )
    report["qualified"] = all(report["checks"].values())
    langs = language(direct)
    same = verified["direct"]["differences"]
    a, both = langs["all"], langs["en"]
    gate = dict(
        en=both["switch"]["native"] > 0.9 * both["count"],
        zh=langs["zh"]["switch"]["native"] < 0.1 * langs["zh"]["count"],
        gain=a["switch"]["exact"] > a["native"]["exact"],
        retained=all(
            langs[k]["switch"]["exact"] >= langs[k]["native"]["exact"]
            for k in ("en", "zh")
        ),
        identical=same["cpu_choice"] == same["records"] == 0,
    )
    assert c.cost(t)["wall_s"] < 1800
    s.end(
        "result",
        t,
        b,
        seal=pin,
        rows=hext,
        drift=drift,
        diagnostic=diagnostic,
        typed=dict(
            rows=direct_pin, groups=langs, checks=gate, qualified=all(gate.values())
        ),
        **report,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
