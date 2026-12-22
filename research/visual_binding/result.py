"""Matched opening, glyph and both-question credit after checking both output archives."""

from __future__ import annotations
import math
import sys
from collections import Counter
import numpy as np

from equisymbol.visual_dialogue import volume, atlas_book, visual_binding as v
from research.visual_quotation import result as prior
from . import study as s, emit
from .study import c, old
from .emit import forms

LEDGER = s.W / "book.jsonl.gz"
OPEN = s.A / "public.jsonl.gz"
PANELS = ("original", "further")
GROUPS = ("sign", "word")
VIEWS = ("typed", "picture")
N = 10000


def diagnostics(r, han):
    t = r["audit"]
    if t is None or t["word"] is None or t["sign"] is None:
        return None
    direction = 1 if han else -1
    odds = t["odds"]
    now = t["sign"]["total"] - t["word"]["total"]
    shift = (t["sign"]["total"] - t["sign"]["high"]) - (
        t["word"]["total"] - t["word"]["high"]
    )

    def loss(x):
        return float(np.logaddexp(0.0, -direction * x))

    return dict(
        legal_nats=loss(now),
        replace_nats=loss(odds),
        product_nats=loss(odds + now),
        correct_class=(direction * odds > 0),
        single=t["signs"] == 1,
        product_flip=t["choices"]["product"] != t["choices"]["replace"],
        legal_flip=t["choices"]["legal"] != t["choices"]["replace"],
        tie=odds == shift,
        possible_tie=abs(odds - shift) < 1e-10,
        gap=odds - shift,
    )


def book_scores(meta, b):
    panel = c.read(old.path("panel"), b[str(old.path("panel"))])
    data = c.read(old.path("result"), b[str(old.path("result"))])
    groups, _ = emit.base.access(panel)
    truth = prior.references(panel)
    receipts = prior.seal.pointers(list(c.consume(prior.GRADES, data["ledger"])))
    with volume.library() as book:
        for r in c.consume(emit.ROWS, meta["files"]["private"]):
            group = r["cohort"]
            row = groups[group][r["ordinal"]]
            k = (group, r["rank"], r["index"], r["view"])
            condition = truth[group, r["rank"]][r["index"]]
            table = emit.base.earlier.named_table(book, row)
            assert row["rank"] == r["rank"] and table.title == row["title"]
            graded = {}
            for mode, u in r["arms"].items():
                res = prior.describe(u["answer"], (row["sheet"], table), condition)
                graded[mode] = dict(
                    **res,
                    title=u["opening"]["title"] == row["title"],
                    changed=u["opening"]["selected"]
                    != r["arms"]["original"]["opening"]["selected"],
                )
            prev = receipts.pop(k)
            assert prev["hits"]["interval"] == graded["original"]["correct"]
            assert prev["queries"]["interval"] == graded["original"]["title"]
            yield {
                k: r[k]
                for k in (
                    "cohort",
                    "pool",
                    "ordinal",
                    "index",
                    "language",
                    "view",
                    "rank",
                )
            } | dict(
                arms=graded,
                read_ns=r["locations_ns"],
                trace=diagnostics(r, r["pool"] == "sign"),
            )
    assert not receipts


def public_scores(meta, b):
    src = c.read(forms.file("source"), b[str(forms.file("source"))])
    prev = c.read(forms.file("result"), b[str(forms.file("result"))])
    keys = emit.source.keys
    rows = c.consume(emit.PUBLIC, meta["files"]["forms"])
    goals = (r for r in c.consume(forms.GOALS, src["files"]["answers"]) if r["damage"])
    earlier = (r for r in c.consume(forms.RESULTS, prev["decisions"]) if r["damage"])
    with atlas_book.open_book() as book:
        for r, y, z in zip(rows, goals, earlier, strict=True):
            assert keys(r) == keys(y) == keys(z)
            present = y["source"] is not None
            grades = {}
            for k, u in r["arms"].items():
                op = u["opening"]
                a = u["answer"]
                opened = op["title"] == y["heading"] and "page" in a
                decision = u["guard"]["decision"]["strongest"]
                sent = decision == "quoted"
                correct = opened and not present and decision == "declined"
                source = None
                if sent:
                    page = v.output.table_for(book, op["title"])
                    row = page.rows[a["position"]]
                    assert row.ink.digest == a["ink"]
                    source = a["ink"]
                    correct = bool(
                        opened
                        and present
                        and len(row.addresses) == 1
                        and row.field == y["role"]
                        and row.addresses[0]["png"] == y["source"]["png"]
                        and source == y["source"]["ink"]
                    )
                grades[k] = dict(
                    opened=opened,
                    decision=decision,
                    ink=source,
                    correct=correct,
                    sent=sent,
                )
            assert grades["original"]["correct"] == z["correct"]["strongest"]
            assert grades["original"]["decision"] == z["decisions"]["strongest"]
            yield dict(
                **keys(r),
                question=r["question"],
                available=present,
                arms=grades,
                trace=diagnostics(r, True),
            )


def ci(value, ix):
    mean = value[ix].mean(axis=1)
    return dict(
        delta=float(value.mean()), limits=np.quantile(mean, [0.025, 0.975]).tolist()
    )


def diag(rows):
    part = [z["trace"] for z in rows if z["trace"] is not None]
    if not part:
        return dict(competing=0)
    return dict(
        competing=len(part),
        **{
            k: sum(int(z[k]) for z in part)
            for k in (
                "correct_class",
                "single",
                "product_flip",
                "legal_flip",
                "tie",
                "possible_tie",
            )
        },
        **{
            k: math.fsum(z[k] for z in part) / len(part)
            for k in ("legal_nats", "replace_nats", "product_nats")
        },
    )


def by(rows):
    return {
        name: {
            k: sum(r["arms"][name][k] for r in rows)
            for k in (
                "title",
                "right",
                "complete",
                "correct",
                "ink",
                "address",
                "changed",
            )
        }
        for name in v.MODES
    }


def report(rows, draws):
    entries = sorted({z["rank"] for z in rows})
    book = {(z["rank"], z["view"], z["index"]): z for z in rows}
    assert len(entries) == 64 and len(book) == len(rows) == 256
    scores = {}
    raw = {}
    for name in v.MODES:
        x = np.array(
            [
                [
                    [int(book[g, m, i]["arms"][name]["correct"]) for i in range(2)]
                    for m in VIEWS
                ]
                for g in entries
            ]
        )
        paired = x.prod(-1)
        raw[name] = (x, paired)
        scores[name] = dict(
            single=int(x.sum()),
            pair=int(paired.sum()),
            both_views=int(paired.prod(-1).sum()),
            by_view=dict(zip(VIEWS, paired.sum(0).tolist())),
        )
    compares = {}
    for name in v.MODES[:-1]:
        a, q = raw["replace"]
        b, r = raw[name]
        compares[name] = {}
        for field, t in [("single", a - b), ("pair", q - r)]:
            count = ci(t.reshape(64, -1).mean(1), draws)
            compares[name][field] = dict(
                **count, gains=int((t == 1).sum()), losses=int((t == -1).sum())
            )
    return dict(
        summary=scores,
        contrasts=compares,
        total=by(rows),
        diagnosis=diag(rows),
        by_condition={
            lang + "_" + view: by(
                [r for r in rows if r["language"] == lang and r["view"] == view]
            )
            for lang in ("en", "zh")
            for view in VIEWS
        },
    )


def open_summary(rows):
    answer = {}
    for k in v.MODES:
        tests = Counter()
        for r in rows:
            a = r["arms"][k]
            old = r["arms"]["original"]
            present = r["available"]
            tests.update(
                dict(
                    records=1,
                    available=present,
                    opened=a["opened"],
                    sent=a["sent"],
                    correct=a["correct"],
                    present_hits=present and a["correct"],
                    missing_hits=not present and a["correct"],
                    false_returns=not present and a["sent"],
                    lost_present=present and old["correct"] and not a["correct"],
                    gained=a["correct"] and not old["correct"],
                    lost=old["correct"] and not a["correct"],
                )
            )
        answer[k] = dict(tests)
    return dict(arms=answer, diagnosis=diag(rows))


def decision(report):
    x = report["further/sign"]
    lower = {k: d["pair"]["limits"][0] > 0 for k, d in x["contrasts"].items()}
    keep = {
        k: g["contrasts"]["original"]["pair"]["limits"][0] >= -0.03
        for k, g in report.items()
        if k != "further/sign"
    }
    enough = min(x["summary"]["replace"]["by_view"].values()) >= 32
    return dict(
        primary=all(lower[k] for k in ("original", "legal"))
        and enough
        and all(keep.values()),
        lower=lower,
        keep=keep,
        enough=enough,
    )


def run(sealed):
    t = s.begin("result")
    meta, b = s.read("seal", sealed)
    rows = list(book_scores(meta, b))
    extra = list(public_scores(meta, b))
    assert len(rows) == 1024 and len(extra) == 768
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    panels = {
        g + "/" + p: report(
            [z for z in rows if z["cohort"] == g and z["pool"] == p],
            rng.integers(64, size=(N, 64), dtype=np.int64),
        )
        for g in PANELS
        for p in GROUPS
    }
    public = {
        lang: open_summary([r for r in extra if r["language"] == lang])
        for lang in ("en", "zh")
    }
    b |= s.bind(s.R / "result.py", old.R / "result.py", forms.R / "result.py")
    gates = decision(panels)
    s.end(
        "result",
        t,
        b,
        seal=sealed,
        seed=s.SEED,
        draws=N,
        book=panels,
        atlas=public,
        grades=c.rows(LEDGER, rows),
        supplement=c.rows(OPEN, extra),
        decision=gates,
    )
    print(gates, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
