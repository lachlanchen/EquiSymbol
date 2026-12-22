"""Carry locations and optional alternate readings to a new bilingual population."""

from __future__ import annotations
import sys
from time import perf_counter_ns as clock
from zipfile import ZipFile
import numpy as np
from equisymbol.visual_dialogue import fallible_writing as rule, search_ink
from research.bilingual_evidence import access, frame, source, edition, study as est
from . import study as s, decision
from .study import c

RAW = "issued.jsonl.gz"


def frozen(replay, fixed, field):
    validate, paths = s.read("replay", replay)
    if not validate["verified"]:
        raise ValueError("Unchecked calibration")
    model = c.read(s.MODEL / "mix.json", validate["asset"])
    assert model["format"] == "writing-clue-v1" and model["bits"] == 60
    params = {k: int(n) for k, n in model["positions"].items()}
    assert params == {k: v["k"] for k, v in validate["independent"].items()}
    rows, series, one = access.seal.closed(fixed)
    other, dense, two = access.learned.closed(field)
    assert (
        other == rows and dense["writer"] == c.read(est.path("seal"), fixed)["writer"]
    )
    add = s.bind(
        s.R / "emit.py",
        s.R / "decision.py",
        est.R / "access.py",
        est.R / "frame.py",
        est.R / "source.py",
        est.R / "edition.py",
        c.M / "search_ink.py",
    )
    merged = paths | one | two | add
    assert all(group.items() <= merged.items() for group in [paths, one, two, add])
    return rows, series, dense, merged, params


def inputs(rows, series, dense):
    written = access.seal.native(rows, series)
    questions = access.learned.native(rows, dense)
    for r, (resp, bank, _), extra in zip(rows, written, questions, strict=True):
        frame.aligned(r, resp)
        frame.aligned(r, bank)
        assert resp["packet"] == bank["input"] == extra["answer"]
        assert bank["donor"] == r["donor"] and resp["view"] == bank["view"]
        yield r, resp, bank


def decide(bank, rec, params):
    base = search_ink.scores(
        np.array(bank["confidence"]),
        np.array(bank["rank"]["optical"]),
        np.array(bank["location"]),
    )["map"]
    f = rule.Channels.observe(base, bank["rank"]["optical"])
    x = rule.Channels.observe(base, bank["rank"]["optical_exchanged"])
    decisions = decision.read(
        f,
        x,
        params["return"],
        params["constant"],
        rec["text"] or "",
        rec["valid"],
        bank["greedy"] if bank["support"]["spelling"] else None,
    )
    for tag in ("map", "combined"):
        if decisions[tag][0] != bank["arms"][tag]["choice"]:
            raise ValueError("Mismatch on unchanged reader")
    return decisions, f.trust(params["return"])


def native(rows, series, dense, params, counts):
    with ZipFile(edition.original("test.zip")) as archive:
        for r, resp, bank in inputs(rows, series, dense):
            begin = clock()
            rec = resp["record"]
            chosen, rho = decide(bank, rec, params)
            select = clock() - begin
            picture = frame.Prints(source.photo(archive, r))
            record = {}
            for name, (i, revise) in chosen.items():
                location = picture.take(bank["boxes"][i])
                local = bank["greedy"][i]
                if revise:
                    assert local["end"] and bank["support"]["spelling"]
                record[name] = dict(
                    choice=i,
                    revision=revise,
                    text=local["text"] if revise else (rec["text"] or ""),
                    stop="end" if revise else rec["stop"],
                    complete=revise or rec["valid"],
                    **location,
                )
            counts["n"] += 1
            counts["sites"] += len(bank["boxes"])
            counts["time_ns"] += select
            yield dict(
                **frame.record(r),
                language=r["language"],
                writer=resp["packet"],
                donor=r["donor"],
                donor_packet=bank["foreign"],
                arms=record,
                trust=rho,
                decision_ns=select,
            )


def main(replay, fixed, field):
    t = s.begin("emit")
    rows, series, dense, b, settings = frozen(replay, fixed, field)
    counts = dict(n=0, sites=0, time_ns=0)
    sha = c.rows(s.W / RAW, native(rows, series, dense, settings, counts))
    assert counts["n"] == est.N
    s.publish(
        "emit",
        t,
        b,
        replay=replay,
        fixed=fixed,
        field=field,
        counts=counts,
        issued=sha,
        settings=settings,
        no_test_reference=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
