"""Enumerate the actual alternatives and authenticate every returned drawing and opening."""

from collections import Counter
from zipfile import ZipFile
from functools import lru_cache
from math import exp, log, fsum, isfinite
import sys
from equisymbol.visual_dialogue import ink, volume, atlas_book, visual_binding as v
from research.visual_quotation import seal as previous
from . import study as s, emit
from .study import c, old
from .emit import forms


def enumerate_all(labels, roles):
    a, b, h = roles
    assert all(isfinite(x) for q in roles for x in q)
    assert len(a) == len(b) == len(h) == len(labels) > 0
    all_ = []
    legal = {"word": [], "sign": []}
    for j in range(len(a)):
        qty = 0
        for i in range(j, -1, -1):
            qty += h[i]
            val = a[i] + qty + b[j]
            interval = (val, i, j)
            all_.append(interval)
            if i == j and labels[i] == v.HAN:
                legal["sign"].append(interval)
            run = labels[i : j + 1]
            if max(run) < v.HAN and min(run) < v.HAN - 2:
                legal["word"].append(interval)
    return dict(original=all_, **legal)


def order(a):
    score, i, j = a
    return -score, j, i


def audit_scan(r, tot):
    trace = r["audit"]
    if trace is None:
        assert all(z["opening"]["reason"] == "no_layout" for z in r["arms"].values())
        tot["empty"] += 1
        return
    labels = trace["labels"]
    totals = {}
    positions = {}
    scores = {}
    choices = trace["choices"]
    odds = trace["odds"]
    assert isfinite(odds)
    assert set(choices) == set(v.MODES)
    for key, rows in enumerate_all(labels, trace["roles"]).items():
        if not rows:
            assert trace[key] is None
            continue
        best, i, j = min(rows, key=order)
        law = trace[key]
        total = best + log(fsum(exp(x - best) for x, _, _ in rows))
        assert abs(law["total"] - total) < 1e-10 and abs(law["high"] - best) < 1e-10
        assert (law["first"], law["last"]) == (i, j)
        assert -1e-10 <= total - best <= log(len(rows)) + 1e-10
        totals[key] = total
        positions[key] = (i, j)
        scores[key] = best
        tot[key + "_intervals"] += len(rows)
    assert trace["signs"] == labels.count(v.HAN)
    old_pos = positions["original"]
    target = {
        "original": old_pos,
        "singleton": positions["sign"] if trace["signs"] == 1 else old_pos,
    }
    legal = set(positions) - {"original"}
    if len(legal) == 2:
        tot["competing"] += 1
        # Calculate in the log domain directly, after enumeration.
        bound = totals["sign"] - scores["sign"] - (totals["word"] - scores["word"])
        delta = odds - bound
        tot["boundary"] += int(abs(delta) < 1e-10)
        for mode in ("legal", "product", "equal", "replace"):

            def key(k):
                value = scores[k]
                if mode in ("equal", "replace"):
                    value -= totals[k]
                if mode in ("product", "replace") and k == "sign":
                    value += odds
                return order((value, *positions[k]))

            target[mode] = positions[min(legal, key=key)]
        if delta > 1e-10:
            assert target["replace"] == positions["sign"]
        if delta < -1e-10:
            assert target["replace"] == positions["word"]
        if trace["signs"] == 1 and odds > 0:
            assert target["replace"] == positions["sign"]
        tot["change_legal"] += target["replace"] != target["legal"]
        tot["change_product"] += target["replace"] != target["product"]
    else:
        tot["ineligible" if not legal else "single_family"] += 1
        for k in v.MODES:
            target.setdefault(k, positions[next(iter(legal))] if legal else old_pos)
    for mode, (i, j) in target.items():
        assert choices[mode] == [i, j]
        item = r["arms"][mode]["opening"]
        assert (
            item["selected"] == list(range(i, j + 1))
            and item["ink"] == labels[i : j + 1]
        )
    tot["scans"] += 1


def old_case(r, y):
    for k in ("cohort", "rank", "index", "ordinal", "pool", "view", "question"):
        assert r[k] == y[k]
    a = r["arms"]["original"]
    assert y["openings"]["interval"] == a["opening"]
    assert y["arms"]["interval"] == a["answer"]


def public_case(r, y):
    assert emit.source.keys(r) == emit.source.keys(y) and r["question"] == y["image"]
    m = r["arms"]["original"]
    a = y["reply"]
    op = m["opening"]
    t = m["answer"]
    assert (a["title"], a["reason"], a["route"]) == (
        op["title"],
        op["reason"],
        m["status"],
    )
    assert a["guard"] == m["guard"] and a["sheet"] == t.get("page")
    assert a["mark"] == t.get("ink") and a["files"] == t.get("files", {})
    assert (a["slot"], a["logits"], a["box"]) == (
        t.get("position"),
        t.get("scores", []),
        t.get("box"),
    )


def check_rows(book, archive, used, previous_rows, subjects, rows, external):
    @lru_cache(maxsize=72)
    def lookup(title):
        return v.output.table_for(book, title)

    @lru_cache(maxsize=64)
    def decoded(a, b):
        return previous.unpack(archive, {"answer.png": a, "answer.eqg": b}, used)

    def load(data):
        return decoded(data["answer.png"], data["answer.eqg"])

    totals = Counter()
    for y, (src, img), r in zip(previous_rows, subjects, rows, strict=True):
        assert src.items() <= r.items() and ink.visual_hash(img) == r["question"]
        assert set(r["arms"]) == set(v.MODES)
        (public_case if external else old_case)(r, y)
        audit_scan(r, totals)
        done = {}
        for rec in r["arms"].values():
            key = tuple(rec["opening"]["selected"])
            if key in done:
                assert done[key] == rec
            else:
                done[key] = rec
                table = lookup(rec["opening"]["title"])
                value = previous.check_answer(rec["answer"], table, load)
                assert value == (rec["status"] == "quoted")
                if external:
                    assert value == (rec["guard"]["decision"]["raw"] == "quoted")
                else:
                    assert rec["guard"] is None
            totals["complete"] += rec["status"] == "quoted"
            totals["arms"] += 1
        assert len(done) == r["unique"]
        totals["records"] += 1
        if totals["records"] % 256 == 0:
            print("records", totals["records"], flush=True)
    return totals


def main(pin):
    t = s.begin("seal")
    meta, b = s.read("emit", pin)
    used = set()
    data = meta["files"]
    d = c.read(old.path("emit"), b[str(old.path("emit"))])
    a = c.read(forms.file("issue"), b[str(forms.file("issue"))])
    rows = c.consume(emit.base.OUTPUT, d["files"]["answers"])
    other = (z for z in c.consume(forms.LOG, a["files"]["outputs"]) if z["damage"])
    with ZipFile(c.check(emit.IMAGES, data["archive"])) as archive:
        with volume.library() as book:
            local = check_rows(
                book,
                archive,
                used,
                rows,
                emit.sources(b),
                c.consume(emit.ROWS, data["private"]),
                False,
            )
        with atlas_book.open_book() as book:
            public = check_rows(
                book,
                archive,
                used,
                other,
                emit.census(b),
                c.consume(emit.PUBLIC, data["forms"]),
                True,
            )
        assert len(used) == len(archive.namelist()) == meta["packets"] and used == set(
            archive.namelist()
        )
    assert (local["records"], public["records"]) == (1024, 768)
    assert local["arms"] + public["arms"] == 10752
    b |= s.bind(s.R / "seal.py", old.R / "seal.py")
    s.end(
        "seal",
        t,
        b,
        emit=pin,
        files=data,
        checks=dict(private=local, public=public, files=len(used)),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
