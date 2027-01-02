"""Reopen every strip and every run. Give the reader no arm, control or reference."""

from collections import Counter
from zipfile import ZipFile
import sys
import secrets

from research.following_ink import verify as past, reserve
from research.ink_translation import verify as previous
from equisymbol.phrase_ink import alphabet
from . import study as s, emit, choice, bank
from .study import c

BLIND = past.BLIND
KEY = past.KEY
JOIN = past.JOIN


def inspect(item, abc, ink, z, seen, counts, rule):
    row = item["actions"]
    trace = item["trace"]
    assert 0 <= len(row) <= 128 and item["mode"] == rule.split("_")[1]
    stop = "limit" if len(row) == 128 else "eos"
    assert item["stop"] == stop
    addr = item["packet"]
    assert bool(row) == bool(addr)
    blob = None
    if addr:
        blob = z.read(addr + ".eqr")
        assert c.digest(blob) == addr
        seen.add(addr)
        assert ink.reopen(blob) == row and item["text"] == ink.display(blob)
    else:
        assert item["text"] == ""
    previous.check_answer("visual", dict(item, edited=0), z, ink, seen, None)
    marks = abc.recover(ink, blob, item["widths"])
    decisions = marks + [0] * (stop == "eos")
    assert len(trace) == len(decisions)
    pos = 0
    for step, (verified, (actual, top, p, peak, proposed)) in enumerate(
        zip(decisions, trace, strict=True)
    ):
        assert (
            proposed == verified == actual
            and 0 <= top < abc.count
            and len(abc.paths[top]) <= 128 - pos
        )
        assert 0 < p <= peak <= 1.000000000001 and (
            item["mode"] == "mark" or actual == top
        )
        size = len(abc.paths[actual])
        assert tuple(row[pos : pos + size]) == abc.paths[actual]
        if item["mode"] == "mark":
            if peak > 0.50000001:
                assert top == actual
        pos += size
        counts["changes"] += int(top != actual)
        counts["multi"] += int(size > 1)
        counts["composed"] += int(len(abc.seeds[actual]) > 1)
    assert pos == len(row)
    counts["decisions"] += len(decisions)
    counts["marks"] += len(row)
    counts["cases"] += 1
    counts[stop] += 1


def ledger(doc, pipe, keys):
    old = s.prior("outputs")
    original = s.prior("verification")
    assert original["outputs"] == doc["previous"] == s.ARCHIVES["outputs"]
    here = s.read("bank", doc["bank"])
    abc = alphabet.Alphabet(c.read(s.file(here, bank.FILE)))
    observed = set()
    pairs = []
    checks = {rule: Counter() for rule in choice.METHODS}
    with ZipFile(s.file(doc, emit.INK)) as z:
        for i, (v, item, prior) in enumerate(
            zip(
                keys,
                s.rows(doc, emit.ROWS),
                s.old.rows(old, emit.original.ANSWERS),
                strict=True,
            )
        ):
            assert i == item["index"] == prior["index"] and item["runs"] == prior[
                "runs"
            ] == list(v)
            assert set(item["answers"]) == set(choice.METHODS)
            for rule, answer in item["answers"].items():
                inspect(answer, abc, pipe.ink, z, observed, checks[rule], rule)
            # The earlier masking code calls the candidate 'full' and its comparator 'write'.
            pairs.append(
                dict(
                    answers=dict(
                        full=item["answers"][doc["method"]],
                        write=prior["answers"]["full"],
                    )
                )
            )
        assert len(z.namelist()) == len(observed) == doc["packets"]
    for rule, v in checks.items():
        actual = doc["measures"][rule]
        assert all(
            v[k] == actual.get(k, 0)
            for k in ("marks", "decisions", "multi", "composed", "limit", "eos")
        )
        assert v["changes"] == actual["changed"] and v["cases"] == len(keys)
    return pairs, checks


def main(pin):
    t, b = s.begin(
        "verification",
        s.R / "verify.py",
        *emit.BINDINGS,
        s.old.R / "verify.py",
        s.old.R / "reserve.py",
        s.initial.R / "verify.py",
        s.initial.R / "reserve.py",
        s.initial.R / "locate.py",
        s.old.path("verification"),
        c.check(s.path("outputs"), pin),
    )
    doc = s.read("outputs", pin)
    pipe, cases, keys, access = emit.questions()
    assert access == list(s.rows(doc, emit.ACCESS))
    reservation = s.prior("reservation")
    past.images(reservation, [v for (p, _), v in cases.items() if p == "document"])
    previous.bind_sources(
        s.old.prior("inputs"), [v for (p, _), v in cases.items() if p != "document"]
    )
    labels, stats = ledger(doc, pipe, keys)
    index = {(r["panel"], r["id"], r["view"]): r["location"] for r in access}
    assert len(index) == len(access) == len(cases) * 2
    secret = secrets.token_bytes(32)
    cards, links, genres = past.conceal(
        s.old.rows(reservation, reserve.ROWS), index, labels, secret
    )
    assert len(links) == 64 and genres == s.prior("verification")["coverage"]
    files = {
        KEY: c.install(s.W / KEY, lambda f: f.write(secret)),
        BLIND: c.rows(s.W / BLIND, cards),
        JOIN: c.rows(s.W / JOIN, links),
    }
    print("checked", sum(v["cases"] for v in stats.values()), len(cards), flush=True)
    s.finish(
        "verification",
        t,
        b,
        outputs=pin,
        files=files,
        checks=stats,
        cards=len(cards),
        conditions=len(links),
        coverage=genres,
        camera=doc["camera"],
        previous=s.ARCHIVES["verification"],
        reservation=s.ARCHIVES["reservation"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
