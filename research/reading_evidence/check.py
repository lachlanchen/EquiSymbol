"""Independent ballot, optical answer and interval reconstruction."""

from collections import Counter
from contextlib import ExitStack
from math import log
from statistics import fmean
import sys
import unicodedata
from zipfile import ZipFile

import numpy as np
from equisymbol.visual_dialogue import print_run, reading, surface
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, png

from . import study as u, write, grade, votes
from .study import c, p, d

STAGE = "check"


def select(rows):
    choices = dict(first=rows[0]["page"])
    for name, kind in (("read", "normal"), ("flat", "normal"), ("rotated", "rotated")):
        scores = []
        for i, x in enumerate(rows):
            a, b = x["by"][kind]["logits"]
            margin = ((a[0] + b[1]) - (a[1] + b[0])) * 0.5
            assert margin == x["by"][kind]["margin"]
            scores.append(margin - (0 if name == "flat" else log(1 + i)))
        choices[name] = rows[scores.index(max(scores))]["page"]
    return choices


def spell(bank, item):
    def asset(key):
        blob = bank.read(item["path"] + key)
        assert c.digest(blob) == item["item"]["record"]["files"][key]
        return blob

    given = item["item"]["record"]["answer"]
    ink = Carrier.receive(lexicon(), asset("written.eqg"))
    assert png(print_run.proof(ink.ink)[0]) == asset("written.png")
    raw = reading.opaque(asset("decisions.eqg"))
    assert raw.fingerprint == given["raw"]
    path = []
    i = 0
    vocab = surface.partner()
    chart = vocab.book()
    for cut, n, tie in given["boundaries"]:
        path.append(surface.Stroke(Folio(raw.cells[i : i + n]), cut, tie))
        i += n
    addresses = [chart.receive(k) for k in path]
    assert addresses == given["feedback"] and i == len(raw)
    assert not set(addresses[:-1]).intersection(vocab.stops)
    expected = path[-1].boundary if addresses[-1] in vocab.stops else "cap"
    assert expected == given["stop"] and (expected != "cap" or len(path) == 96)
    regenerated = chart.render(path)
    assert regenerated.strip_labels() == ink.ink
    try:
        text = vocab.joint.alphabet.spelling.bytes(regenerated).decode()
        assert "".join(ink.characters) == text
    except UnicodeDecodeError:
        text = None
    assert text == given["text"] and given["valid"] == (
        text is not None and expected in {"stop", "close"}
    )
    return text if given["valid"] else None


def compare(texts, key, book):
    def normalized(x):
        s = unicodedata.normalize("NFKC", x).casefold()
        if not book:
            return " ".join(s.split())
        out = ""
        for i, x in enumerate(s):
            if x.isspace():
                continue
            if unicodedata.category(x)[0] == "P":
                if i + 1 == len(s) or not s[i + 1].isdecimal():
                    continue
                if x != "-" and (not i or not s[i - 1].isdecimal() or x not in ".,:/"):
                    continue
            out += x
        return out

    values = {normalized(a) for a in (key if book else [key])}
    values.discard("")
    return {k: normalized(v or "") in values for k, v in texts.items()}


def replay(report):
    released = u.read("seal", report["seal"])
    chosen = u.read("write", released["write"])
    trials = u.read("votes", chosen["votes"])
    pubs, external = (
        p.read("write", chosen["books"]),
        d.read("write", chosen["reports"]),
    )
    pairs, _ = grade.inputs(released, report["book_check"], report["report_check"])
    predictions = u.rows(chosen, write.LEDGER)
    measured = u.rows(report, grade.ROWS)
    completed = positions = 0
    with ExitStack() as files:
        new = files.enter_context(ZipFile(u.file(chosen, write.INK)))
        literature = files.enter_context(ZipFile(p.file(pubs, write.books.INK)))
        for i, ((example, target, key), raw, saved) in enumerate(
            zip(pairs, predictions, measured, strict=True)
        ):
            assert example["i"] == i == raw["i"] == saved["i"]
            ballot = c.read(u.file(trials, votes.name(i)))
            pages = select(ballot["rows"])
            assert pages == ballot["choice"]
            pictures = {r["page"]: r["rgb"] for r in ballot["rows"]}
            assert list(pictures) == example["top"]
            by_rgb = {}
            with ExitStack() as single:
                origin = (
                    literature
                    if i < 72
                    else single.enter_context(
                        ZipFile(d.file(external, write.reports.name(example["group"])))
                    )
                )
                for rgb, item in raw["rows"].items():
                    by_rgb[rgb] = spell(origin if item["saved"] else new, item)
                    completed += 1
                    positions += len(item["item"]["record"]["answer"]["feedback"])
            hit = compare(by_rgb, key, i < 72)
            for k, index in pages.items():
                yes = target == index
                exact = hit[pictures[index]]
                assert (
                    dict(answer=exact, page=yes, joint=yes and exact)
                    == saved["arms"][k]
                )
            assert saved["covered"] == (target in pictures)
    assert completed == released["unique"] and positions == released["steps"]
    return measured, dict(
        streams=completed,
        positions=positions,
        occurrences=sum(len(q["results"]) for q, _, _ in pairs),
    )


def intervals(pool, out, book):
    rng = np.random.Generator(np.random.PCG64(512137))
    n = 9 if book else 64
    groups = [[r for r in pool if r["group"] == g] for g in range(n)]
    assert all(groups) and len(pool) == out["n"] == sum(map(len, groups))
    sample = (
        rng.integers(8, size=(9, 10000, 8)).transpose(1, 0, 2)
        if book
        else rng.integers(n, size=(10000, n))
    )
    worst = 0.0
    for k in ("read", "flat", "rotated", "first"):
        for event in ("page", "answer", "joint"):
            for key, filtered in (
                ("raw", pool),
                ("if_present", [r for r in pool if r["covered"]]),
            ):
                assert out[key][k][event] == sum(q["arms"][k][event] for q in filtered)
            mean = fmean(fmean(z["arms"][k][event] for z in g) for g in groups)
            assert abs(out["equal"][k][event] - mean) < 1e-13
            if k == "read":
                continue
            cells = [
                [int(t["arms"]["read"][event]) - int(t["arms"][k][event]) for t in g]
                for g in groups
            ]
            seen = Counter(y for g in cells for y in g)
            ref = out["versus"][k][event]
            assert seen[1] == ref["gain"] and seen[-1] == ref["loss"]
            if book:
                vals = (
                    np.asarray(cells)[np.arange(n)[None, :, None], sample].sum((1, 2))
                    / 72
                )
            else:
                vals = np.asarray([fmean(cell) for cell in cells])[sample].sum(1) / n
            lo, hi = np.quantile(vals, [0.025, 0.975])
            worst = max(
                worst,
                abs(ref["low"] - lo),
                abs(ref["high"] - hi),
                abs(ref["mean"] - fmean(map(fmean, cells))),
            )
    for k in ("page", "joint"):
        joint = out["raw"]["read"][k] * 2 > out["n"] and out["equal"]["read"][k] > 0.5
        for control in ("first", "rotated"):
            joint = joint and out["versus"][control][k]["low"] > 0
        assert out["positive"][k] == joint
    assert worst < 1e-13
    return float(worst)


def main(pin):
    t, b = u.begin(
        STAGE,
        u.R / "check.py",
        u.R / "grade.py",
        u.R / "votes.py",
        u.R / "seal.py",
        u.R / "write.py",
        u.path("result"),
    )
    report = u.read("result", pin)
    rows, proof = replay(report)
    diff = max(
        intervals(rows[:72], report["summary"]["books"], True),
        intervals(rows[72:], report["summary"]["reports"], False),
    )
    u.publish(STAGE, t, b, result=pin, intervals=18, maximum_error=diff, **proof)


if __name__ == "__main__":
    main(*sys.argv[1:])
