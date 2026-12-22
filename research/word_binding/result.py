"""Join the two authenticated releases only after complete pixel verification."""

import sys
from collections import Counter
from research.glyph_reentry import result as prior, source as glyphs
from research.printed_address import result as old
from . import study as s, seal, score, source
from .study import c, pages

LEDGER = "location.jsonl.gz"


def access(pin, previous):
    closed, b = s.read("seal", pin)
    if not closed["passed"] or closed["counts"]["decisions"] != 1584 * 3 * 8:
        raise ValueError("Open study")
    r, before = seal.opened(closed["emit"])
    assert before.items() <= b.items()
    check, h = s.optics.read("recount", previous)
    assert check["verified"] and check["cases"] == 1584
    result, h2 = s.optics.read("result", check["result"])
    _, more, entry, refs, answers, credits, _ = prior.access(
        result["seal"], result["named"]
    )
    assert entry["detector"] == c.read(s.path("fit"), r["fit"])["detector"]
    assert entry["matcher"] == c.read(s.path("fit"), r["fit"])["matcher"]
    return r, b | h | h2 | more, refs, answers, credits


def grade(r, ref, credit, names, trained):
    assert r["ordinal"] == ref["ordinal"] == credit["ordinal"] and r["id"] == ref["id"]
    assert r["rgb"] == ref["rgb"] == credit["image"]
    values = {}
    for view in s.VIEWS:
        choices = {}
        for k, a in r["views"][view]["arms"].items():
            ended = a["stop"] == "end"
            correct = ended and pages.text(a["reading"]) == ref["name"]
            choices[k] = score.outcome(
                old.evaluate(a, ref, correct)["iou"], correct, ended
            )
        if view != "erased":
            y = credit["views"][view]
            for k in score.BASES:
                choices[k] = score.outcome(
                    y["spatial"][k]["iou"], y["exact"], y["finished"]
                )
        values[view] = choices
    peak = max(old.evaluate(dict(box=z), ref, False)["iou"] for z in r["boxes"])
    window = r["queries"]["intact"]["count"] == len(ref["question"].split())
    return dict(
        ordinal=r["ordinal"],
        image=r["rgb"],
        narrow=ref["narrow"],
        short=credit["below_one_row"],
        unseen=ref["name"] not in names,
        not_answer=ref["name"] not in trained,
        window_equal=window,
        window_different=not window,
        best=peak,
        views=values,
    )


def pairs(refs, answers, items):
    cases = pages.pairs(refs)
    by_pair = {}
    for k in s.MODES + score.BASES:

        def hit(i, j):
            a = (
                items[i]["views"]["intact"]["arms"][k]
                if k in s.MODES
                else answers[i]["views"]["intact"]["maps"][k]
            )
            return old.evaluate(a, refs[j], False)["hit"]

        by_pair[k] = [
            (hit(i, i) and hit(j, j), hit(i, j) and hit(j, i)) for i, j in cases
        ]
    return score.paired(cases, by_pair)


def interaction(items):
    out = {}
    for v in s.VIEWS:
        t = Counter()
        for x in items:
            d = x["views"][v]["detail"]
            i = x["views"][v]["arms"]["binding"]["index"]
            t.update(
                regions=len(x["boxes"]),
                changed=len(d["changed"]),
                any_change=int(bool(d["changed"])),
                self_change=int(i in d["changed"]),
                other_change=int(any(j != i for j in d["changed"])),
                certified=d["certified"],
                simple=d["simple"],
            )
        out[v] = dict(t)
    return out


def main(pin, previous):
    t = s.begin("result")
    r, b, refs, answers, credits = access(pin, previous)
    b = b | s.bind(s.R / "score.py", s.R / "result.py", s.optics.R / "result.py")
    rows, _, _ = source.roster(r["source"])
    observed, _ = glyphs.read(s.SOURCE, [glyphs.KEYS])
    names = {
        v["text"] for v in c.consume(glyphs.KEYS, observed["files"][glyphs.KEYS.name])
    }
    trained = {z["name"] for z in rows}
    items = list(seal.records(r))
    grades = [
        grade(i, a, g, names, trained)
        for i, a, g in zip(items, refs, credits, strict=True)
    ]
    groups = {
        k: score.group([g for g in grades if k == "all" or g[k]]) for k in score.GROUPS
    }
    assert groups["all"]["photos"] == 1349 and groups["all"]["n"] == 1584
    assert groups["all"]["views"]["intact"]["distribution"]["hit"] == 935
    assert groups["short"]["n"] == 608 and groups["narrow"]["n"] == 1159
    comp = score.intervals(grades)
    p = pairs(refs, answers, items)
    assert p["n"] == 159
    decision = score.decision(comp, p)
    ledger = c.rows(s.W / LEDGER, grades)
    print(groups["all"]["views"]["intact"], decision, flush=True)
    s.publish(
        "result",
        t,
        b,
        seal=pin,
        previous=previous,
        groups=groups,
        pairs=p,
        contrasts=comp,
        decision=decision,
        intervention=interaction(items),
        draws=10000,
        seed=s.SEED,
        ledger=ledger,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
