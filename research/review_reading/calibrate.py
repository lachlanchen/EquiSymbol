"""Balanced single threshold for the presence of support, learnt on other titles."""

from collections import Counter
from fractions import Fraction
from itertools import groupby
import math
import sys
from zipfile import ZipFile

from research.turn_memory.emit import Payloads
from research.visual_reading import reserve as printing
from research.customer_questions.grade import score
from . import inference as use, study as s
from .study import c


def cutoff(rows):
    """Sweep tied blocks. Failures never become correct through calibration."""
    positive = negative = 0
    values = []
    for rec, refs in rows:
        positive += bool(refs)
        negative += not refs
        if rec["failure"] is not None:
            continue
        a = {**rec["choices"]["best"], "failure": None}
        accepted = score(dict(a, reject=False), refs)[2]
        declined = score(dict(a, reject=True), refs)[2]
        values.append(
            (
                float(rec["odds"]),
                Fraction(accepted).limit_denominator(10**6),
                int(declined),
            )
        )
    assert positive > 0 and negative > 0 and len(values)
    values.sort()
    assert all(math.isfinite(k) for k, _, _ in values)
    gain = sum(v for _, v, _ in values)
    declines = 0

    def decision(t):
        return (
            (gain / positive + Fraction(declines, negative)) / 2,
            declines,
            t,
            float(gain / positive),
        )

    top = decision(math.nextafter(values[0][0], -math.inf))
    for level, block in groupby(values, key=lambda r: r[0]):
        for _, p, z in block:
            gain -= p
            declines += z
        top = max(top, decision(level))
    u, d, t, p = top
    return dict(
        threshold=t,
        balanced=float(u),
        numerator=u.numerator,
        denominator=u.denominator,
        positive=positive,
        negative=negative,
        admitted=len(values),
        declines=d,
        answer_f1=p,
        decline_accuracy=d / negative,
    )


def print_page(font, value):
    value = s.previous.address(value)
    if not font.supports(value):
        return None
    return printing.encode(font.print(value)[0], "clean")


def rows(font, net, meta, save, clock, counts):
    for d in s.DOMAINS:
        for i, x in enumerate(s.raw(d, "train", labels=True)):
            if not s.cal(d, x["title"]):
                continue
            p, q = print_page(font, x["context"]), print_page(font, x["question"])
            result = use.one(net, p, q, save)
            clock["all"] += result["seconds"]
            for k, v in result.get("parts", {}).items():
                clock[k] += v
            counts[d] += 1
            yield dict(
                id=c.digest(x["id"]), ordinal=i, domain=d, refs=s.answers(x), **result
            )
        print(d, counts[d], round(clock["all"], 2), flush=True)


def main(arm, pin):
    assert arm in s.ARMS
    t, b = s.begin(
        "calibrate-" + arm,
        s.ROOT / "calibrate.py",
        s.previous.ROOT / "grade.py",
        s.path("review"),
        gpu=True,
    )
    checkpoint = s.read("review", pin)
    fit = s.read("course", checkpoint["course"])
    c.verify(fit["files"])
    font = printing.Print("en")
    b.update(c.pins([font.path] + [s.archive(d, "train") for d in s.DOMAINS]))
    board = s.energy.energy()
    net, meta, links = use.model(checkpoint, arm)
    b.update(links)
    tape = f"calibrate-{arm}.zip"
    ledger = f"calibrate-{arm}.jsonl.gz"
    counts = Counter()
    clock = Counter()
    with ZipFile(s.WORK / tape, "x", allowZip64=True) as z:
        save = Payloads(z)
        docs = list(rows(font, net, meta, save, clock, counts))
        assert len(docs) == fit["partition"]["calibrate"] == sum(counts.values())
        answer = cutoff((v, v["refs"]) for v in docs)
        assert answer["admitted"] > 0.75 * len(docs)
        for x in docs:
            use.with_decisions(x, meta, answer["threshold"])
        encoded = c.rows(s.WORK / ledger, docs)
    s.finish(
        "calibrate-" + arm,
        t,
        b,
        board=board,
        arm=arm,
        fit=pin,
        counts=counts,
        seconds=clock,
        tuned=answer,
        files={ledger: encoded, tape: c.sha(s.WORK / tape)},
        unique=len(save.seen),
        **meta,
    )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
