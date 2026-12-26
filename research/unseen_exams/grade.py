"""Unblind only a complete, externally sealed panel. Do not publish wording."""

from collections import Counter
from statistics import median
import sys
import numpy as np

from . import study as s
from .study import c

PRINTS = ("proportional", "fixed_cells")


def legit(closure):
    if not closure["verified"] or closure["labels_read"] or closure["documents"] < 16:
        raise ValueError("Missing independent check of all outputs")


def no_spaces(t):
    return "".join((t or "").split())


def flags(r, gold):
    natural = r["stop"] in (("eos",) if r["arm"] == "text" else c.STOP)
    actual = no_spaces(r["answer"])
    return dict(
        actual=actual,
        natural=natural,
        credit=bool(r["clear"] and natural and actual and actual == no_spaces(gold)),
        valid=r["clear"],
        capped=r["stop"] == "cap",
        seconds=r["seconds"],
        positions=r["positions"],
        steps=r["steps"],
    )


def compare(A, B, draw):
    """Rows are whole documents. Fractional scores average two questions."""
    diff = A - B
    lo, hi = np.percentile(diff[draw].mean(axis=1), [2.5, 97.5])
    return dict(
        delta=float(diff.mean()),
        lo=float(lo),
        hi=float(hi),
        gains=int((diff > 0).sum()),
        losses=int((diff < 0).sum()),
    )


def table(pages, answers, raw):
    acc = {}
    assert len(pages) == len(answers)
    for r in raw:
        i = r["i"]
        p, ref = pages[i], answers[i]
        assert (
            r["id"] == p["id"] == ref["id"] and r["genre"] == ref["genre"] == p["genre"]
        )
        item = ref["gold"][r["q"]][0]
        gold = item["text"]
        assert p["passage"][item["start"] : item["stop"]] == gold
        address = r["arm"], r["view"], r["face"], i, r["q"]
        if address in acc:
            raise ValueError("Duplicate answer")
        acc[address] = flags(r, gold)
    return acc


def counts(grid, ids, arm, view, face):
    records = [[grid[arm, view, face, i, j] for j in (0, 1)] for i in ids]
    f = np.asarray([[x["credit"] for x in row] for row in records], dtype=int)
    both = f.prod(axis=1)
    flat = [r for items in records for r in items]
    seconds = [r["seconds"] for r in flat]
    summary = dict(
        questions=len(flat),
        hit=int(f.sum()),
        both=int(both.sum()),
        repeated=sum(
            bool(a["actual"]) and a["actual"] == b["actual"] for a, b in records
        ),
        incomplete=sum(not x["natural"] for x in flat),
        cap=sum(v["capped"] for v in flat),
        unclear_or_blank=sum(not v["valid"] for v in flat),
        seconds=sum(seconds),
        median_after_first_s=median(seconds[1:]),
        first_s=seconds[0],
        positions=sum(x["positions"] for x in flat),
        steps=sum(x["steps"] for x in flat),
    )
    return summary, f, both


def panel(grid, ids, chosen):
    if not ids:
        return dict(documents=0)
    n = len(ids)
    draw = np.random.Generator(np.random.PCG64(s.SEED)).integers(0, n, (10000, n))
    text, _, native = counts(grid, ids, "text", "normal", "typed")
    views = {}
    solved = {}
    contrasts = {}
    washed = {}
    criteria = dict(size=n >= 32)
    for a in dict.fromkeys(("original", "plane", chosen)):
        faces = {}
        signals = []
        for face in PRINTS:
            faces[face], f, both = counts(grid, ids, a, "normal", face)
            signals.append(f)
            if a != chosen:
                continue
            contrasts["both_vs_text_" + face] = compare(both, native, draw)
            if face == PRINTS[0]:
                criteria["proportional_pairs"] = 4 * int(both.sum()) >= n
            for what in s.VIEWS[1:]:
                key = what + "_" + face
                washed[key], blank, _ = counts(grid, ids, a, what, face)
                contrasts[key] = compare(f.mean(axis=1), blank.mean(axis=1), draw)
                criteria[key + "_hits"] = 8 * int(blank.sum()) <= 2 * n
                criteria[key + "_lower"] = contrasts[key]["lo"] > 0
        stable = signals[0] * signals[1]
        solved[a] = stable.prod(axis=1)
        faces["all_four"] = int(solved[a].sum())
        faces["same_question_both_prints"] = int(stable.sum())
        views[a] = faces
    for a in ("original", "plane"):
        contrasts["all_four_vs_" + a] = compare(solved[chosen], solved[a], draw)
    criteria["gain"] = contrasts["all_four_vs_original"]["lo"] > 0
    return dict(
        documents=n,
        typed=text,
        visual=views,
        erased=washed,
        paired=contrasts,
        checks=criteria,
        passes_all=all(criteria.values()),
    )


def main(pin):
    started = s.begin("result")
    closed = s.read("sealed", pin)
    legit(closed)
    meta = s.read("reservation", closed["reservation"])
    bind = closed["bindings"] | s.bind(s.path("sealed"), s.R / "grade.py")
    raw = list(c.consume(s.LEDGER, closed["ledger"]))
    arm = closed["chosen"]
    assert len(raw) == closed["calls"] and arm in s.ARMS[1:]
    assert meta["documents"] == closed["documents"] and meta["paired"]
    pages = list(c.consume(s.PAGES, meta["files"][s.PAGES.name]))
    answers = list(c.consume(s.KEYS, meta["files"][s.KEYS.name]))
    assert (
        len(pages) == meta["documents"]
        and Counter(p["genre"] for p in pages) == meta["genres"]
    )
    grid = table(pages, answers, raw)
    n = len(pages)
    assert len(grid) == 2 * n * (9 if arm == "plane" else 11)
    detail = {
        g: panel(grid, [i for i, p in enumerate(pages) if p["genre"] == g], arm)
        for g in s.GENRES
    }
    all_docs = panel(grid, list(range(n)), arm)
    assert bool(meta["primary"]) == all_docs["checks"]["size"]
    s.publish(
        "result",
        started,
        bind,
        chosen=arm,
        documents=n,
        primary=meta["primary"],
        passed=all_docs["passes_all"],
        total=all_docs,
        genres=detail,
        seed=s.SEED,
        draws=10000,
        ledger=closed["ledger"],
        sealed=pin,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
