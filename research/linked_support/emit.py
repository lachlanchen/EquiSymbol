"""Apply the same one-question camera with a fixed advisory at the end."""

import sys
from time import perf_counter
from zipfile import ZipFile
import torch

from research.screen_energy import readers, emit as parent
from equisymbol import reading_support as head
from . import study as s, source, render, fit
from .study import c

LOG = "events.jsonl.gz"
CACHE = "packets.zip"
POLICY = "recommendations.jsonl.gz"


def cases(pin):
    atlas = s.read("render", pin)
    inputs = s.read("source", atlas["source"])
    rows = list(s.rows(inputs, source.SOURCES))
    addresses = list(s.rows(atlas, render.ADDRESSES))
    assert len(rows) == 192 + inputs["stress"]
    assert [v["corpus"] for v in rows[192:]] == ["squad"] * inputs["stress"]
    assert {v["corpus"] for v in rows[:192]} == {"wiki", "reddit"}
    info = parent.items(rows[:192], [v for v in addresses if v["index"] < 192])
    stress = []
    for v in addresses:
        if v["index"] < 192:
            continue
        i = v["index"]
        assert rows[i]["id"] == v["id"] and v["view"] == "phone"
        for j in (0, 1):
            stress.append(
                dict(
                    position=i,
                    id=v["id"],
                    source=i,
                    slot=j,
                    corpus="squad",
                    view="phone",
                    page=v["images"][0]["sha"],
                    question=v["images"][j + 1]["sha"],
                )
            )
    assert len(stress) == inputs["stress"] * 2
    with ZipFile(s.file(atlas, render.MEDIA)) as bank:
        data = {k: bank.read(k) for k in bank.namelist()}
        assert len(data) == len(bank.infolist()) and all(
            c.digest(v) == k for k, v in data.items()
        )
    data[None] = None
    return dict(intact=info["intact"], other=info["other"], stress=stress), data


def policy(pin):
    return {
        k: head.Model.restore(v) for k, v in s.read("fit", pin)["estimators"].items()
    }


def flag(tape, pair, packets):
    for i, event in enumerate(tape):
        measured = fit.measure(event, packets)
        if measured is None:
            estimates = {}
        else:
            values = measured["values"]
            estimates = head.compare(
                pair, values, measured["reverse"], measured["peak"]
            )
        yield dict(
            index=i,
            measure=measured,
            scores=estimates,
            accepted=[k for k, v in estimates.items() if head.decide(v)],
        )


def main(pin, fit_pin):
    t, b = s.begin(
        "read",
        s.R / "source.py",
        s.R / "fit.py",
        s.R / "render.py",
        s.R / "emit.py",
        s.EYE,
        s.GP / "readers.py",
        s.GP / "emit.py",
        "research/stream_camera/seal.py",
        "research/printed_questions/emit.py",
        "research/printed_questions/prepare.py",
        c.check(s.path("render"), pin),
        c.check(s.path("fit"), fit_pin),
        *readers.resources("lines"),
        gpu=True,
    )
    pair = policy(fit_pin)
    groups, pixels = cases(pin)
    assert [len(groups[r]) for r in ("intact", "other")] == [768, 192]
    board = s.energy.energy()
    tick = perf_counter()
    system = readers.Lines()
    torch.cuda.synchronize()
    setup = perf_counter() - tick
    print("ready", system.info["parameters"], round(setup, 2), flush=True)
    observations = []
    sessions = {}
    with ZipFile(s.W / CACHE, "x", allowZip64=True) as z:
        add = parent.writer(z)
        for group, calls in groups.items():
            records, sessions[group] = parent.run(group, calls, pixels, system, add)
            observations.extend(records)
            print(group, len(records), sessions[group]["stops"], flush=True)
    meter = s.energy.measure(board)
    assert meter["allocated"] < 23 << 30
    files = {CACHE: c.sha(s.W / CACHE), LOG: c.rows(s.W / LOG, observations)}
    start = perf_counter()
    with ZipFile(s.W / CACHE) as z:
        outcome = list(flag(observations, pair, fit.Packets(z)))
    elapsed = perf_counter() - start
    assert len(observations) == len(outcome)
    files[POLICY] = c.rows(s.W / POLICY, outcome)
    for name, cache in [(LOG, observations), (POLICY, outcome)]:
        # Packet coordinates preserve sequence order, and JSON has only arrays.
        for disk, record in zip(c.consume(s.W / name, files[name]), cache, strict=True):
            assert disk == c.orjson.loads(c.orjson.dumps(record))
    s.finish(
        "read",
        t,
        b,
        render=pin,
        fit=fit_pin,
        calls=len(observations),
        model=system.info,
        files=files,
        setup_seconds=setup,
        measurement_including_readback=elapsed,
        sessions=sessions,
        meter=meter,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
