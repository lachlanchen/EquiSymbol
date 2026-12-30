"""Apply the same one-question camera with a fixed advisory at the end."""

import sys
from time import perf_counter
from zipfile import ZipFile
import torch

from research.screen_energy import readers, emit as parent
from equisymbol import phrase_risk as head
from . import study as s, source, render, train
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
        k: head.Credibility.restore(v)
        for k, v in s.read("fit", pin)["calibration"].items()
    }


class Lines(readers.Lines):
    @torch.inference_mode()
    def __init__(self, fitted):
        self.core, self.reader = readers.vision.native("cuda:0", False)
        self.info = readers.ledger(self.reader)
        assert self.info == fitted["reader"]
        engines, _ = train.restore(fitted, "cuda:0")
        old = self.core.system.attention
        self.core.system.attention = head.Run(old.scorer, old.lexicon, engines, True)
        self.info.update(
            reader=readers.vision.p.ROOT,
            camera=self.reader.sensor.release,
            both=readers.ledger(self.reader)["parameters"],
            per_detector=fitted["arms"]["local"]["parameters"],
        )
        assert (
            self.info["both"] == self.info["parameters"] + 2 * self.info["per_detector"]
        )

    def ask(self, page, q):
        # Discard any trace interrupted on the previous request.
        tapped = self.core.system.attention
        tapped.take()
        reply, memo = super().ask(page, q)
        return reply, (memo, tapped.take())

    @staticmethod
    def trace(value, memo, add):
        old, fields = memo
        return readers.Lines.trace(value, old, add) | {"signals": fields}


def measure(trace):
    if trace is None:
        return None
    q, n = trace["question"]["marks"], trace["page"]["marks"]
    end = 0
    readings = []
    for row in trace["signals"]:
        assert row["start"] == end and end < row["end"] <= n
        end = row["end"]
        assert sum(row["width"]) == q and set(row["scores"]) == set(s.ARMS)
        readings.append(head.combine(row))
    assert end == n and readings
    if trace["word"] is not None:
        return None
    (i,) = (
        j
        for j, row in enumerate(trace["signals"])
        if row["start"] <= trace["start"] < row["end"]
    )
    row = trace["signals"][i]
    top = max(range(len(row["width"])), key=lambda t: row["scores"]["local"][t])
    begin = sum(row["width"][:top])
    r = trace["answer"]["marks"]
    assert trace["end"] - trace["start"] == r
    return dict(
        owner=i,
        maximum=top,
        range=[begin, begin + row["width"][top]],
        risk=readings[i],
        peak=trace["probability"],
        q=q,
        n=n,
        r=r,
    )


def flag(tape, scales):
    for i, event in enumerate(tape):
        measured = measure(event["trace"])
        scores = (
            {}
            if measured is None
            else head.assess(
                scales, *(measured[k] for k in ("risk", "peak", "n", "q", "r"))
            )
        )
        yield dict(
            index=i,
            measure=measured,
            scores=scores,
            accepted=[k for k, v in scores.items() if v > head.LIMIT],
        )


def main(pin, fit_pin):
    t, b = s.begin(
        "read",
        s.R / "source.py",
        s.R / "train.py",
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
    fitted = s.read("fit", fit_pin)
    assert fitted["render"] == pin
    pair = policy(fit_pin)
    groups, pixels = cases(pin)
    assert [len(groups[r]) for r in ("intact", "other")] == [768, 192]
    board = s.energy.energy()
    tick = perf_counter()
    system = Lines(fitted)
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
    outcome = list(flag(observations, pair))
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
        measuring_seconds=elapsed,
        sessions=sessions,
        meter=meter,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
