"""Compare questions, orders and the published earlier reader on the fixed panels."""

import sys

import numpy as np

from equisymbol.marked_paragraphs import measure as m
from research.ink_in_context import study as old, compose
from . import capture, freeze, study as s
from .study import c

LEDGER = "transitions.jsonl.gz"
MODELS = (*m.ALL, "predict")
DRAWS = 10000


def roles(a, b, targets):
    # A correct location with different pixels, or correct pixels at a different
    # location, is a miss. Never infer an address from a nearby visible sign.
    result = []
    for record, view in zip((a, b), s.VIEWS, strict=True):
        people = targets[view]
        for choice in record:
            if choice["stop"] == "abstain":
                result.append(None)
                continue
            possible = [
                i
                for i, t in enumerate(people)
                if t["rect"] == choice["box"]["rect"]
                and t["key"] == choice["box"]["key"]
            ]
            assert len(possible) <= 1
            result.append(possible[0] if possible else -1)
    assert len(result) == 4
    return result


def assess(values):
    flags = [v == i % 2 for i, v in enumerate(values)]
    red = [v == 1 - i % 2 for i, v in enumerate(values)]
    return dict(
        positions=values,
        exact=sum(flags),
        all=int(all(flags)),
        opposite=sum(red),
        reverse=int(all(red)),
        missing=values.count(None),
        other=values.count(-1),
        third=sum(1 for v in values if v is not None and v >= 2),
    )


def one(index, source, target, controls, pair, view, reference):
    n = source["source"]
    assert all(
        source[k] == controls[k] for k in ("key", "lang", "style", "article", "source")
    )
    assert index == controls["i"]
    assert view["plain"]["png"] == source["images"]["plain"]
    assert len(view["plain"]["proposals"]) == controls["plain_count"]
    ok = 0
    possible = 0
    compose.verify_swap(target)
    for h in s.VIEWS:
        assert source["images"][h] == pair[h]["source"] == view[h]["png"]
        assert len(target[h]) == (2 if n == "two" else 4)
        for i, t in enumerate(target[h]):
            if t["rect"] in view[h]["proposals"]:
                ok += int(i <= 1)
                possible += 1
    assert ok == controls["desired"] and possible == controls["exact"]
    reads = {}
    for k in m.ALL:
        choices = [pair[h]["arms"][k] for h in s.VIEWS]
        result = assess(roles(*choices, target))
        assert result["exact"] <= ok
        reads[k] = result
    p = controls["arms"]["predict"]
    reads["predict"] = assess(p["roles"])
    assert (
        reads["predict"]["all"],
        reads["predict"]["exact"],
        reads["predict"]["reverse"],
    ) == (p["all"], p["individual"], p["reverse"])
    for data in reads.values():
        assert (
            sum(data[x] for x in ("missing", "other", "opposite", "third", "exact"))
            == 4
        )
    assert not reads["before"]["all"]
    return dict(
        ordinal=index,
        study=n,
        lang=source["lang"],
        style=source["style"],
        key=source["key"],
        cluster=source["key"] if n == "two" else source["article"],
        models=reads,
        plain=bool(controls["plain_count"]),
        available=ok == 4,
        proposals=possible,
        prior=reference,
    )


def inference(rows):
    # One draw is a complete article group. A linked translation need not
    # have the same multiplicity as an article available in just one language.
    ids = {}
    a = [ids.setdefault(row["cluster"], len(ids)) for row in rows]
    count = len(ids)
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    draws = rng.integers(count, size=(DRAWS, count))
    total = np.bincount(a)[draws].sum(1)

    def measure(changes):
        observed = np.bincount(a, weights=changes)[draws].sum(1) / total
        lo, hi = np.percentile(observed, [2.5, 97.5])
        return dict(estimate=float(changes.mean()), lo=float(lo), hi=float(hi))

    def tab(arm, name):
        return np.array([r["models"][arm][name] for r in rows], np.int64)

    entries = {}
    for arm in MODELS:
        d = {
            k: int(tab(arm, k).sum())
            for k in (
                "all",
                "exact",
                "missing",
                "opposite",
                "third",
                "reverse",
                "other",
            )
        }
        d["whole"] = measure(tab(arm, "all"))
        d["request"] = measure(tab(arm, "exact") / 4)
        entries[arm] = d
    comparisons = {}
    for arm in (*[x for x in MODELS if x != "pair"], "reverse"):
        whole = tab("pair", "all") - (
            tab("pair", "reverse") if arm == "reverse" else tab(arm, "all")
        )
        each = tab("pair", "exact") - (
            tab("pair", "opposite") if arm == "reverse" else tab(arm, "exact")
        )
        comparisons[arm] = dict(
            gain=int((whole > 0).sum()),
            loss=int((whole < 0).sum()),
            whole=measure(whole),
            request=measure(each / 4),
        )
    return dict(
        n=len(rows),
        calls=4 * len(rows),
        articles=count,
        plain=sum(r["plain"] for r in rows),
        possible=sum(r["available"] for r in rows),
        scores=entries,
        against=comparisons,
    )


def decisions(groups):
    first = groups["four"]

    def positive(key):
        return first["against"][key]["whole"]["lo"] > 0

    prior = groups["two"]["against"]["predict"]["whole"]["estimate"]
    question = positive("reverse") and positive("before")
    better = positive("change")
    recommend = (
        positive("local")
        and positive("predict")
        and first["scores"]["pair"]["all"] > first["n"] / 2
        and prior >= -0.03
    )
    return dict(question=question, training=better, eligible=recommend)


def main(pin):
    t, b = s.begin(
        "result",
        s.R / "grade.py",
        s.R / "capture.py",
        s.R / "freeze.py",
        c.check(s.path("reopen"), pin),
    )
    opened = s.read("reopen", pin)
    assert opened["ledger"]["decisions"] == 11880
    doc = s.read("freeze", opened["freeze"])
    for name in doc["files"]:
        s.file(doc, name)
    photos = s.read("capture", doc["capture"])
    assert photos["source"] == s.SOURCE
    items = list(s.rows(doc, freeze.OUT))
    assert (
        len(items) == 1188
        and sum(len(t) for row in items for t in row["arms"].values()) == 11880
    )
    idx = {(r["n"], r["role"]): r for r in items}
    crops = {
        (r["n"], r["role"]): r
        for r in s.rows(photos, capture.DOC)
        if r["role"] != "fit"
    }
    assert len(crops) == 1782 and len(idx) == 1188
    # Only now access the earlier grades and the original answer locations.
    past = c.read(old.E / "result.json", s.PRIOR)
    origins = old.receive("sources", s.SOURCE)
    assert (
        past["grades"] == s.OLD_GRADES
        and past["reference"] == origins["private"]["reference"]
    )
    controls = list(c.consume(old.E / "grades.jsonl.gz", past["grades"]))
    targets = list(c.consume(compose.DEST / "reference.jsonl.gz", past["reference"]))
    public = s.cases()
    b.update(
        c.pins(
            [
                old.E / "result.json",
                old.E / "grades.jsonl.gz",
                old.E / "sources.json",
                old.E / "cases.jsonl.gz",
            ]
        )
    )
    assert len(controls) == len(public) == len(targets) == 594
    rows = []
    for i, p in enumerate(public):
        rows.append(
            one(
                i,
                p,
                targets[i],
                controls[i],
                {k: idx[i, k] for k in s.VIEWS},
                {k: crops[i, k] for k in old.MODES},
                s.PRIOR,
            )
        )
    groups = {}
    for name in ("two", "four"):
        selected = [x for x in rows if x["study"] == name]
        groups[name] = inference(selected)
        for tag in sorted({r["lang"] for r in selected}):
            k = name + "-" + tag
            groups[k] = inference([x for x in selected if x["lang"] == tag])
            for arm in ("individual", "all", "reverse"):
                assert (
                    groups[k]["scores"]["predict"][
                        "exact" if arm == "individual" else arm
                    ]
                    == past["groups"][k]["arms"]["predict"][arm]
                )
        print(
            name,
            groups[name]["articles"],
            {k: v["all"] for k, v in groups[name]["scores"].items()},
            flush=True,
        )
    assert (groups["two"]["n"], groups["four"]["n"]) == (256, 338)
    assert (
        groups["two"]["scores"]["predict"]["all"],
        groups["four"]["scores"]["predict"]["all"],
    ) == (143, 181)
    decision = decisions(groups)
    print(decision, flush=True)
    files = {LEDGER: c.rows(s.W / LEDGER, rows)}
    s.finish(
        "result",
        t,
        b,
        reopen=pin,
        freeze=opened["freeze"],
        previous=s.PRIOR,
        reference=past["reference"],
        files=files,
        groups=groups,
        decision=decision,
        seed=s.SEED,
        draws=DRAWS,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
