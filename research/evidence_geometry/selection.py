"""Select the short model before generating any replies on the independent articles."""

from __future__ import annotations
import sys
from time import perf_counter

from research.stream_legend import read, sha, write
from research.glyph_law.inputs import bounds, receipt
from research.stream_exam_kit import load_rows, save_rows
from research.question_change import paths as d

from . import analysis as a, grade, emit, release, reserve as r

DEV = r.PUBLIC / "development.json"
RESULT = r.PUBLIC / "result.json"
OUT = r.PUBLIC / "selection.json"


def ledger(stage):
    return r.PRIVATE / (stage + "-scores.gz")


def code():
    return dict(**grade.code(), **{"research/evidence_geometry/selection.py": sha(__file__)})


def verify(pin):
    if not __debug__:
        raise ValueError("Require active selection checks")
    x = d.read(OUT, pin)
    dev = d.read(DEV, x["development"])
    assert dev["code"] == code()
    assert sha(ledger("development")) == dev["ledger"]
    header = d.read(emit.paths("development")[0], dev["native"])
    assert dev["release"] == x["release"] == header["bindings"]["models"]
    assert header["bindings"]["decision"] is None and dev["generator"] == emit.history()["inputs"][1]
    assert list(header["models"]) == list(release.ARMS) and x["plan"] == release.PLAN
    assert dev["selection"] == a.nominate(dev["stats"])
    assert x == dict(
        development=x["development"], release=dev["release"], plan=release.PLAN, **dev["selection"]
    )
    return x


def pool(records, names):
    def price(keys):
        cases = [x for x in records if x["key"] in keys]
        data = a.measure(cases, names)
        assert all(x["questions"] == 32 * len(keys) for x in data.values())
        return data

    return dict(
        core=price(r.CORE), bilingual=price(r.BILINGUAL), by_collection={k: price([k]) for k in r.NAMES}
    )


def main(pin, gen=None):
    t = perf_counter()
    c = bounds(8, False)
    import cv2

    cv2.setNumThreads(1)
    fresh = gen is not None
    stage = "fresh" if fresh else "development"
    file = RESULT if fresh else DEV
    if not __debug__ or file.exists() or ledger(stage).exists() or (not fresh and OUT.exists()):
        raise FileExistsError("Preserve measured replies and decisions")
    model, generator, records = grade.recount(stage, pin, gen)
    if fresh:
        checkpoint = model["bindings"]["decision"]
        x = verify(checkpoint)
        assert list(model["models"]) == ["bound", x["short"]]
        names = tuple(model["models"])
        stats = a.estimate(records, names, fresh=True)
        clock = pool(records, names)
        decision = a.decision(
            stats, clock, x["for_cost"], x["short"], model, generator, allow=x["meets_development"]
        )
    else:
        assert tuple(model["models"]) == release.ARMS
        old = grade.merge(records)
        names = (*release.ARMS, "bound")
        gen = old["inputs"][1]
        checkpoint = None
        stats = a.estimate(records, names, fresh=False)
        clock = a.measure(records, names)
        for k, cost in clock.items():
            if k.startswith(("bound-", "qwen-")):
                assert cost == old["timing"][k]
        decision = a.nominate(stats)
    h = save_rows(ledger(stage), records)
    assert records == list(load_rows(ledger(stage), h))
    cost = receipt(c, t)
    assert cost["seconds"] < 5400 and not cost["swap_bytes"]
    result = dict(
        code=code(),
        release=model["bindings"]["models"],
        native=pin,
        generator=gen,
        nomination=checkpoint,
        articles=len(records),
        ledger=h,
        timing=clock,
        stats=stats,
        selection=decision,
        cost=cost,
    )
    if fresh:
        assert sha(OUT) == checkpoint
    write(file, result)
    if not fresh:
        write(OUT, dict(development=sha(DEV), release=result["release"], plan=release.PLAN, **decision))
        assert verify(sha(OUT)) == read(OUT)
    print("verified", stage, len(records), sha(file), sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
