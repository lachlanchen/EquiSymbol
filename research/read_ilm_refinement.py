"""Reconstruct all free output pixels and both readouts, before opening target keys."""

from collections import Counter
from functools import lru_cache
import sys
from time import perf_counter

from research import (
    emit_ilm_refinement as emit,
    read_stream_renderings as rd,
    read_ilm_singles as parent,
)
from research.stream_legend import read, sha, write
from research.stream_exam_kit import save_rows, load_rows

NOTE = emit.BASE / "interpretation.json"
ROWS = emit.LOCAL / "readings.jsonl.gz"
PRIOR = "2da716b4394f2cdb3477f03a5f0ca2e6291d642b8216b0e4ffd4adfe382e059d"


def binding(key):
    return dict(
        code=sha(__file__),
        raw=key,
        original=PRIOR,
        reading=parent.binding(emit.extract.PREVIOUS),
    )


def convert(freeze, counts):
    reader = rd.pen.visual.Interpreter.load(read(rd.plan.PUBLIC.parent / "fit.json")["replay"])
    known = lru_cache(maxsize=16384)(rd.plan.Sources().joint.known)
    text, ink = rd.raw.painter.standard()
    bank = rd.dictionary(text, ink.numpy())
    old = iter(load_rows(parent.ROWS, read(parent.NOTE)["readings"]))
    for i, (header, answers) in enumerate(emit.opened(freeze)):
        out = {}
        for arm, answer in answers.items():
            base = rd.prior.inspect(answer, reader, known)
            alternative = rd.match(base, answer, bank, counts[arm], require=True)
            counts[arm].update(
                rows=1, pictures=len(base["images"]), lifted=base["lifted"], uncertain=base["low"]
            )
            out[arm] = dict(reader=base, unique=alternative)
        if header["split"] not in emit.data.SPLITS:
            earlier = next(old)
            assert header["uid"] == earlier["uid"]
            assert (
                header["split"].removeprefix("old_") == earlier["split"]
                and header["layout"] == earlier["layout"]
            )
            assert all(out[a] == v for a, v in earlier["outputs"].items())
        if (i + 1) % 128 == 0:
            print("read", i + 1, flush=True)
        yield dict(**header, outputs=out)
    assert i + 1 == emit.N and next(old, None) is None


def verified(pin):
    if not __debug__ or sha(NOTE) != pin:
        raise ValueError("Signed readout required")
    r = read(NOTE)
    assert binding(r["bind"]["raw"]) == r["bind"]
    report = emit.authenticated(r["bind"]["raw"])
    for x, y in zip(emit.ledger(report), load_rows(ROWS, r["readings"]), strict=True):
        assert all(x[k] == v for k, v in y.items() if k != "outputs")
        for arm in emit.ARMS:
            for reading in ("reader", "unique"):
                wire = x["replies"][arm] or {}
                ans = y["outputs"][arm][reading]
                assert (ans["hash"], ans["stop"]) == (wire.get("answer"), wire.get("stop", "capacity"))
    return r


def main(pin):
    t = perf_counter()
    root = rd.cpu()
    if NOTE.exists() or ROWS.exists():
        raise FileExistsError("Already read")
    freeze = emit.authenticated(pin)
    parent.verified(PRIOR)
    counts = {k: Counter() for k in emit.ARMS}
    key = save_rows(ROWS, convert(freeze, counts))
    assert all(v["rows"] == emit.N for v in counts.values())
    cost = rd.receipt(root, t)
    assert cost["seconds"] < 2700 and not cost["swap_bytes"]
    write(NOTE, dict(bind=binding(pin), readings=key, counts=counts, cost=cost))
    verified(sha(NOTE))
    print(sha(NOTE), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
