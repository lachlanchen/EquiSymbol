"""Measure the transfer of pictured answers with question and page held fixed."""

from time import perf_counter
from collections import defaultdict
import sys

from research.stream_legend import write, sha
from research.stream_exam_kit import load_rows
from research.drawing_order.result import old, compare, hits, SEEDS, LAYOUT, DRAWS

from . import train as t, interpret as a, emit as e
from .sources import PUBLIC, CODE, s, EARLIER

OUT = PUBLIC / "decision.json"
NAMES = (*t.ARMS, "rehearse", "combined")
NEW = (*NAMES, "full")
CONTRASTS = (("linked", "present"), *((k, u) for k in t.ARMS for u in ("rehearse", "combined")))


def illustrated(queries):
    out = {}
    comparisons = (*CONTRASTS, *[(arm, "full") for arm in t.ARMS])
    for reworded in (False, True):
        cells = {}
        for layout in LAYOUT:
            rows = queries[reworded, layout]
            assert len(rows) == 512
            col = {"primary": compare(rows, "strict", NEW, comparisons, SEEDS[layout], True)}
            for split, n in (("dev", 37), ("test", 91)):
                selected = [r for r in rows if r["split"] == split]
                assert len(selected) == 4 * n
                seed = SEEDS[layout] if reworded else old.SEEDS[split]
                col[split] = dict(
                    **compare(selected, "strict", NEW, comparisons, seed), counts=hits(selected, NEW)
                )
            cells[layout] = col
        out["rewritten" if reworded else "original"] = cells
    for r, u, v, w in zip(*(queries[i, k] for i in (False, True) for k in LAYOUT), strict=True):
        assert r["question"] == u["question"] and v["question"] == w["question"]
        assert (
            r["question"] != v["question"]
            and r["article"] == v["article"]
            and u["article"] == w["article"]
        )
        assert (
            len(
                {
                    (row["number"], row["language"], row["split"], row["family"], row["reverse"])
                    for row in (r, u, v, w)
                }
            )
            == 1
        )
    return out


def credit(q, dictionary, earlier):
    primary = [q["rewritten"][k]["primary"]["contrasts"] for k in LAYOUT]
    advantage = all(r["linked-present"]["interval"][0] > 0 for r in primary)
    every = [panel[k][split] for panel in q.values() for k in LAYOUT for split in ("dev", "test")]
    assert len(every) == 8
    gates = {}
    for arm in t.ARMS:
        c = dict(
            absolute=all(5 * row["totals"][arm] >= 4 * row["n"] for row in every),
            larger=all(row["contrasts"][arm + "-full"]["interval"][0] > -0.05 for row in every),
            dictionary=dictionary["contrasts"][arm + "-combined"]["interval"][0] >= -0.02,
            opened=earlier["opened"]["contrasts"][arm + "-guided"]["interval"][0] > 0,
        )
        gates[arm] = dict(**c, passed=all(c.values()))
    order = ("linked", "present") if advantage else ("present", "linked")
    return dict(
        messages=advantage,
        eligibility=gates,
        choice=next((k for k in order if gates[k]["passed"]), None),
    )


def evaluate(records):
    pages = defaultdict(list)
    dictionary = []
    earlier = defaultdict(list)
    for i, r in enumerate(records):
        assert r["reworded"] == (i < 1024)
        if r["kind"] == "new":
            pages[r["reworded"], r["layout"]].append(r)
        elif r["kind"] == "dictionary":
            dictionary.append(r)
        else:
            assert r["kind"] == "earlier"
            earlier[r["layout"]].append(r)
    assert i + 1 == 6144 and len(dictionary) == 2048 and set(earlier) == {"opened", "given"}
    q = illustrated(pages)
    d = compare(dictionary, "exact", NAMES, CONTRASTS, old.SEEDS["dictionary"])
    assert d["families"] == 1033 and d["totals"]["combined"] == 1906
    profiles = {
        k: old.frequency([r for r in dictionary if k in r["books"]], "exact", NAMES)
        for k in sorted({k for r in dictionary for k in r["books"]})
    }
    past = {}
    for layout, rows in earlier.items():
        assert len(rows) == 1024
        arms = (*NAMES, "guided")
        view = compare(
            rows, "main", arms, (*CONTRASTS, *[(k, "guided") for k in t.ARMS]), old.SEEDS["earlier"]
        )
        past[layout] = dict(**view, counts=hits(rows, arms, "main"))
    assert past["opened"]["totals"]["guided"] == 417 and past["given"]["totals"]["guided"] == 477
    return dict(pictures=q, dictionary=d, books=profiles, earlier=past, decision=credit(q, d, past))


def replay(result):
    prior = s.check.read(s.PUBLIC / "decision.json", EARLIER)
    for mode in ("original", "rewritten"):
        for layout in LAYOUT:
            x = result["pictures"][mode][layout]
            y = prior["pictures"][mode][layout]
            for split in ("primary", "test", "dev"):
                for key in ("rehearse", "combined", "full"):
                    assert x[split]["totals"][key] == y[split]["totals"][key]
                    if split != "primary":
                        assert x[split]["counts"][key] == y[split]["counts"][key]
    for arm in ("rehearse", "combined"):
        assert result["dictionary"]["totals"][arm] == prior["dictionary"]["totals"][arm]
        for k in ("given", "opened"):
            assert result["earlier"][k]["counts"][arm] == prior["earlier"][k]["counts"][arm]


def run(pin):
    root = s.bounds(8, False)
    start = perf_counter()
    if OUT.exists():
        raise FileExistsError(OUT)
    r = a.verify(pin)
    joint = load_rows(a.TABLE, r["ledger"])
    m = evaluate(joint)
    replay(m)
    write(
        OUT,
        dict(
            readings=pin,
            ledger=r["ledger"],
            draws=DRAWS,
            code=sha(CODE / "result.py"),
            **m,
            cost=e.g.receipt_for_seal(root, start),
        ),
    )
    print(m["decision"], sha(OUT), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
