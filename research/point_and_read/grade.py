"""A whole decision means the same heading and the exact ordered original glyphs."""

from statistics import median
from collections import Counter
import sys
import numpy as np
from equisymbol.visual_dialogue import named_drawings as nd
from . import study as s, write as w
from .study import c

ARMS = (
    "original",
    "compact",
    "single",
    "old_list",
    "old_title",
    "supplied",
    "supplied_old",
)
VIEWS = ("standard", "serif")
LANG = ("en", "zh")
HITS = "outcomes.jsonl.gz"


def control(seq, tab, *, labels=True):
    if tab is None:
        return dict(status="no_title", cells=[])
    req = nd.Sequence(**seq)
    status, _, cells = req.read(*tab.render(labels=labels))
    return dict(status=status, cells=[g.digest for g in cells])


def build(book, person, case, side, old, new, keys):
    slot = case["index"]
    h = person["head"]
    assert old["key"] == new["key"] == f"{slot}-{side}"
    missing = case["order"] == "absent"
    fields = case["fields"]
    pictures = person["pictures"]
    expected = [pictures.get(k) for k in fields]
    assert missing == (None in expected)
    goal = [keys[f] for f in fields]

    def sheet(title):
        return (
            s.prior.table(book, title)
            if title is not None and book.lookup(title) is not None
            else None
        )

    right = sheet(h)
    title = new["head"]
    first = new["focus"]["first"]
    configs = {
        "compact": (title, new),
        "original": (old["head"], old),
        "single": (first, new),
        "old_list": (title, old),
        "old_title": (old["head"], new),
        "supplied": (h, new),
        "supplied_old": (h, old),
    }
    result = {}
    for arm, (head, r) in configs.items():
        seq = r["sequence"]
        x = control(seq, right if head == h else sheet(head))
        if arm in w.ARMS:
            assert x["cells"] == r["cells"]
            if head is not None:
                assert x["status"] == r["status"]
            x.update(
                status=r["status"],
                issuer=r["reply"],
                packet=r["answer"],
                seconds=r["seconds"],
            )
        success = head == h and (
            x["status"] == "unavailable" and seq["captions"] == goal
            if missing
            else x["status"] == "complete" and x["cells"] == expected
        )
        result[arm] = dict(
            **x, head=head, opened=head == h, order=seq["captions"] == goal, hit=success
        )
    same = (
        result["supplied"]["cells"]
        == control(new["sequence"], right.rotated())["cells"]
    )
    blank = control(new["sequence"], right, labels=False)
    return dict(
        family=case["family"],
        head=h,
        lang=case["lang"],
        direction=case["order"],
        style=case["style"],
        index=slot,
        side=side,
        source=new["source"],
        requested=fields,
        expected=expected,
        predictions=result,
        invariant=same,
        erased_labels=len(blank["cells"]),
        inspected=len(new["focus"]["points"]),
        lower=new["focus"]["lower"],
    )


def compare(a, b, ix):
    v = np.asarray(a, dtype=np.int8) - np.asarray(b, dtype=np.int8)
    lo, hi = np.quantile(v[ix].mean(1), [0.025, 0.975])
    return dict(
        gains=int((v > 0).sum()),
        losses=int((v < 0).sum()),
        delta=float(v.mean()),
        interval=[float(lo), float(hi)],
    )


def counts(rows, n, ix):
    panels = {}
    both = {}
    for side in VIEWS:
        positive = [r for r in rows if r["side"] == side and r["direction"] != "absent"]
        negative = [r for r in rows if r["side"] == side and r["direction"] == "absent"]
        assert len(positive) == 2 * n and len(negative) == n
        stats = {}
        ok = {}
        for k in ARMS:
            a = [r["predictions"][k] for r in positive]
            z = [r["predictions"][k] for r in negative]
            ok[k] = np.all(np.array([x["hit"] for x in a]).reshape(n, 2), axis=1)
            assert [(x["family"], x["direction"]) for x in positive] == [
                (i, j) for i in range(n) for j in ("first", "second")
            ]
            stats[k] = dict(
                closed=sum(bool(x["cells"]) for x in a),
                opened=sum(x["opened"] for x in a),
                order=sum(x["order"] for x in a),
                hits=sum(x["hit"] for x in a),
                both=int(ok[k].sum()),
                refused_correct=sum(x["hit"] for x in z),
                false_return=sum(bool(x["cells"]) for x in z),
            )
        panels[side] = dict(
            scores=stats,
            contrasts={
                k: compare(ok["compact"], ok[k], ix) for k in ARMS if k != "compact"
            },
        )
        both[side] = ok
    controls = [r for r in rows if r["side"] == "erased"]
    assert len(controls) == n * 2
    return dict(
        views=panels,
        all_four={k: int((both["standard"][k] & both["serif"][k]).sum()) for k in ARMS},
        across=compare(
            both["standard"]["compact"] & both["serif"]["compact"],
            both["standard"]["original"] & both["serif"]["original"],
            ix,
        ),
        title_erased={
            k: dict(
                opened=sum(x["predictions"][k]["opened"] for x in controls),
                exact=sum(x["predictions"][k]["hit"] for x in controls),
                issued=sum(bool(x["predictions"][k]["cells"]) for x in controls),
            )
            for k in w.ARMS
        },
    )


def main(pin):
    t, b = s.begin("result", s.R / "grade.py", s.path("sealed"))
    frozen = s.read("sealed", pin)
    assert frozen["verified"]
    d = s.read("reservation", frozen["reservation"])
    n = len(d["people"])
    book = s.atlas.Atlas()
    streams = [
        c.consume(s.W / k / "checked.jsonl.gz", frozen["arms"][k]["ledger"])
        for k in ("original", "compact")
    ]
    rows = []
    for (j, side, h), old, new in zip(w.cases(d), *streams, strict=True):
        case = d["cases"][j]
        assert h == case["files"][side] == new["source"] == old["source"]
        rows.append(
            build(book, d["people"][case["family"]], case, side, old, new, d["keys"])
        )
    ledger = c.rows(s.A / HITS, rows)
    assert len(rows) == 16 * n
    ix = np.random.default_rng(s.SEED).integers(n, size=(10000, n))
    outcomes = {k: counts([r for r in rows if r["lang"] == k], n, ix) for k in LANG}
    checks = dict(
        complete_rotation=all(row["invariant"] for row in rows),
        blank=not any(row["erased_labels"] for row in rows),
    )
    for lang, a in outcomes.items():
        checks[lang + "_gain"] = (
            a["views"]["standard"]["contrasts"]["original"]["interval"][0] > 0
        )
        for side, z in a["views"].items():
            u = z["scores"]["compact"]
            checks[lang + "_" + side + "_coverage"] = u["both"] * 4 >= n * 3
            checks[lang + "_" + side + "_absent"] = u["false_return"] * 20 <= n
    costs = {}
    for arm in w.ARMS:
        r = s.read(arm, frozen["pins"][arm])
        durations = [x["predictions"][arm]["seconds"] for x in rows]
        assert (
            r["warm"] == median(durations[1:])
            and abs(sum(durations) - r["batch_inference"]) < 1e-7
        )
        costs[arm] = {
            k: r[k]
            for k in (
                "warm",
                "load",
                "first",
                "batch_wall",
                "batch_inference",
                "model",
                "peak",
            )
        }
    s.publish(
        "result",
        t,
        b,
        sealed=pin,
        ledger=ledger,
        families=n,
        observations=len(rows),
        draws=len(ix),
        seed=s.SEED,
        performance=outcomes,
        checks=checks,
        passed=all(checks.values()),
        timings=costs,
        warm_ratio=costs["original"]["warm"] / costs["compact"]["warm"],
        points=Counter(r["inspected"] for r in rows),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
