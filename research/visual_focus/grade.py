"""The paired score uses the observed stop and every original answered rectangle."""

from __future__ import annotations
import sys
from collections import Counter
import numpy as np

from research.visual_library import grade as old
from . import replies as r, choose as d, questions as printq
from .replies import vl, v, c

RESULT = d.E / "result.json"
SCORES = d.W / "scores.jsonl.gz"
GROUP = ("sign", "word")
LANG = ("en", "zh")
DRAWS = 10000


def load(pin):
    seal = c.read(r.SEAL, pin)
    rec, model = r.verified(seal["emit"])
    assert all(seal[key] == rec[key] for key in ("bindings", "files", "members", "fit"))
    items = r.lists(model)
    for k in r.PANELS:
        assert seal["counts"][k] == rec["counts"][k] == len(items[k]) * 4
    assert (
        sum(rec["counts"].values())
        == seal["counts"]["generated"]
        == seal["counts"]["point"]
    )
    assert seal["counts"]["altered"] == sum(
        len(j["questions"]) for j in items["fresh"] if j["pool"] == "sign"
    )
    f = d.verify(model["source"])
    # References are read only below the joint custody check.
    refs = {
        "fresh": list(c.consume(d.W / "references.jsonl.gz", f["files"]["references"])),
        "reused": list(
            c.consume(
                vl.SOURCE / "references.jsonl.gz",
                c.read(vl.E / "requests.json", d.SHELF)["files"]["references"],
            )
        ),
    }
    packets = c.consume(r.DEST / r.FILES[0], seal["files"][r.FILES[0]])
    evidence = {}
    with v.library() as book:
        for panel in r.PANELS:
            linked = []
            for x, key in zip(items[panel], refs[panel], strict=True):
                old.verify_key(book, x, key)
                output = next(packets)
                assert output["rank"] == x["rank"] and output["panel"] == panel
                linked.append((key, output))
            evidence[panel] = linked
    assert next(packets, None) is None
    return seal, model, evidence


def measure(point, xy):
    predicted = point["point"]
    take = point["crop"] is not None
    assert take == (predicted is not None and predicted["visible"] >= 0.5)
    if xy is None:
        return dict(taken=take)
    gap = (
        max(abs(predicted[k] - n) for k, n in zip(("x", "y"), xy, strict=True))
        if take
        else None
    )
    return dict(taken=take, within=bool(take and gap <= 5), error=gap)


def decision(key, q, output, arm):
    origin = output["generated"]["record"]
    match = output["focus"]["match"]
    reading = match["title"] if (match and arm == "point") else None
    proposed = reading or (origin["text"] if origin["valid"] else None)
    exact = proposed == key["title"]
    lookup = bool(proposed and v.normalized(proposed) == key["catalogue"])
    row = output["arms"][arm]
    if lookup:
        assert (
            row["status"] == "opened" and row["input"]["rgb"] == key["images"]["clear"]
        )
    packet = row["answer"]
    marks = packet["marks"] if packet is not None else []
    ink = marks == q["marks"]
    stop = bool(packet and packet["stop"] == "stop")
    good = bool(stop and ink and lookup)
    return dict(
        name=proposed,
        verbatim=exact,
        lookup=lookup,
        stopped=stop,
        ink=ink,
        complete=good,
        opened=row["status"] == "opened",
        addressed=bool(reading),
        edited=not output["reused"] and arm == "point",
        marks=marks,
    )


def family(key, output, inventory):
    questions = []
    for q, turn in zip(key["questions"], output["turns"], strict=True):
        assert q["question"] == turn["question"]
        xy = None
        if key["pool"] == "sign":
            pic, xy = printq.imprint(q["text"], q["serif"], q["damage"], r.slot(key, q))
            assert r.ink.visual_hash(pic) == q["question"]
        one = dict(
            question=q["question"],
            lang=LANG[q["zh"]],
            variant=q["variant"],
            raw=measure(turn["focus"], xy),
            altered=measure(turn["altered"]["focus"], xy)
            if "altered" in turn
            else None,
            arms={a: decision(key, q, turn, a) for a in r.ARMS},
        )
        questions.append(one)
    assert sorted((t["lang"], t["variant"]) for t in questions) == [
        (lang, i) for lang in LANG for i in (0, 1)
    ]
    return dict(
        panel=output["panel"],
        family=key["family"],
        rank=key["rank"],
        title=key["title"],
        pool=key["pool"],
        kind=key["kind"],
        available=key["title"] in inventory,
        turns=questions,
    )


def group(cases):
    return np.array(
        [
            [sum(t["arms"][a]["complete"] for t in row["turns"]) / 4 for a in r.ARMS]
            for row in cases
        ]
    )


def paired(cases):
    rates = group(cases)
    diff = rates[:, 1] - rates[:, 0]
    rng = np.random.default_rng(d.SEED)
    lo, hi = np.quantile(
        diff[rng.integers(len(diff), size=(DRAWS, len(diff)))].mean(1), [0.025, 0.975]
    )
    return dict(
        seed=d.SEED, draws=DRAWS, mean=float(diff.mean()), low=float(lo), high=float(hi)
    )


def totals(cases, langs):
    qs = [t for row in cases for t in row["turns"] if t["lang"] in langs]
    out = dict(
        families=len(cases),
        requests=len(qs),
        arms={},
        location={},
        heading_in_alphabet=sum(row["available"] for row in cases),
    )
    counts = Counter()
    first = {}
    for name in r.ARMS:
        fields = (
            "verbatim",
            "lookup",
            "complete",
            "opened",
            "stopped",
            "ink",
            "addressed",
            "edited",
        )
        rec = {k: sum(t["arms"][name][k] for t in qs) for k in fields}
        pairs = [
            [t["arms"][name]["complete"] for t in row["turns"] if t["lang"] == lang]
            for row in cases
            for lang in langs
        ]
        rec.update(
            both=sum(all(p) for p in pairs),
            pairs=len(pairs),
            all_four=sum(
                all(t["arms"][name]["complete"] for t in row["turns"]) for row in cases
            )
            if len(langs) == 2
            else None,
        )
        out["arms"][name] = rec
    for t in qs:
        before, now = (t["arms"][a] for a in r.ARMS)
        changes = []
        for k in ("complete", "verbatim"):
            if now[k] != before[k]:
                changes.append(k + ("_gain" if now[k] else "_loss"))
        if now["addressed"]:
            changes.append("address_right" if now["verbatim"] else "address_wrong")
            if now["complete"]:
                changes.append("address_complete")
        elif now["complete"]:
            changes.append("fallback_complete")
        if not now["complete"]:
            changes.append("wrong_page" if not now["lookup"] else "wrong_response")
        for k in changes:
            counts[k] += 1
            first.setdefault(k, t["question"])
    for kind in ("raw", "altered"):
        records = [t[kind] for t in qs if t[kind] is not None]
        if records:
            errors = [p["error"] for p in records if p.get("error") is not None]
            out["location"][kind] = dict(
                cases=len(records),
                selected=sum(p["taken"] for p in records),
                within=sum(p.get("within", False) for p in records)
                if "within" in records[0]
                else None,
                median_linf=float(np.median(errors)) if errors else None,
            )
    counts.update(
        {
            k: 0
            for k in (
                "complete_gain",
                "complete_loss",
                "verbatim_gain",
                "verbatim_loss",
                "address_wrong",
            )
        }
    )
    out.update(counts=counts, first=first)
    return out


def pool(rows):
    return dict(
        both=totals(rows, LANG),
        languages={lang: totals(rows, (lang,)) for lang in LANG},
        change=paired(rows),
    )


def check(t):
    sign, word = t["sign"], t["word"]
    n = sign["both"]["requests"]
    active = sign["both"]["arms"]["point"]
    return dict(
        heading=active["verbatim"] * 5 >= n * 4,
        answer=active["complete"] * 5 >= n * 4,
        gain=sign["change"]["low"] > 0,
        word=word["change"]["low"] >= -0.05,
    )


def grade(pin):
    start = c.start()
    seal, model, raw = load(pin)
    abc = r.alphabet.load(model["alphabet"])
    names = frozenset(abc.names)
    cases = {
        s: [family(x, y, names) for x, y in group_rows] for s, group_rows in raw.items()
    }
    total = {
        s: {p: pool([item for item in records if item["pool"] == p]) for p in GROUP}
        for s, records in cases.items()
    }
    gates = check(total["fresh"])
    trace = c.rows(SCORES, (x for group_rows in cases.values() for x in group_rows))
    doc = dict(
        freeze=pin,
        fit=seal["fit"],
        scores=trace,
        gates=gates,
        accepted=all(gates.values()),
        panels=total,
        cost=c.cost(start),
    )
    for s, panel in total.items():
        for p, vv in panel.items():
            print(
                s,
                p,
                {a: b["complete"] for a, b in vv["both"]["arms"].items()},
                vv["change"],
            )
    print("sealed", c.save(RESULT, doc), gates, doc["cost"])


if __name__ == "__main__":
    grade(*sys.argv[1:])
