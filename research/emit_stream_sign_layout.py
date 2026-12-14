"""Preserve every whole-image score before comparing it with the reservation."""

from __future__ import annotations
from time import perf_counter
import sys
from zipfile import ZipFile
import numpy as np

from radial.stream_one_sign import Sensor
from research import train_stream_sign_layout as training
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

source = training.material
old = source.previous
OUT = source.PUB / "freeze.json"
DATA = source.HOME / "scores.jsonl.gz"
SCRIPT = "research/emit_stream_sign_layout.py"


def controls():
    return {**old.bindings(), SCRIPT: sha(SCRIPT)}


def inputs():
    for i, raw in old.inputs():
        yield "former", i, raw
    with ZipFile(source.MATERIAL / "new.zip") as z:
        for i, name in enumerate(z.namelist()):
            assert name == f"{i:04}.png"
            yield "additional", i, z.read(name)
    for i, (_, raw) in enumerate(source.book.pictures(source.BOOK)):
        yield "book", i, raw


def models(pin):
    fit = training.verify(pin)
    eye = Sensor.open(training.FROZEN, fit["weights"], fit["calibration"]["threshold"])
    _, parent, fixed = old.restore(source.PLAIN)
    return eye, parent, fixed


def restore(pin):
    if not __debug__ or not pin or sha(OUT) != pin:
        raise ValueError("Supply the archived probabilities")
    base = read(OUT)
    assert base["code"] == controls() and base["former"] == source.PLAIN
    eye, parent, fixed = models(base["fit"])
    assert eye.threshold == base["threshold"] and parent.threshold == base["parent_threshold"]
    scores = list(load_rows(DATA, base["scores"]))
    assert len(scores) == base["n"]
    for i, r in enumerate(scores):
        assert i == r["id"]
        assert 0 <= r["p"] <= 1 and r["direct"] == (r["p"] > eye.threshold)
        assert 0 <= r["parent_p"] <= 1 and r["parent_direct"] == (r["parent_p"] > parent.threshold)
        if i < len(fixed):
            assert r["parent_p"] == fixed[i]["p"] and fixed[i]["png"] == r["png"]
    return base, eye, scores


def main(pin):
    t = perf_counter()
    cg = cpu()
    assert __debug__ and not DATA.exists() and not OUT.exists()
    code = controls()
    eye, parent, fixed = models(pin)
    rows = []
    for i, (k, j, raw) in enumerate(inputs()):
        pre = fixed[j] if k == "former" else old.decide(raw, parent)
        trial = old.decide(raw, eye)
        assert all(trial[v] == pre[v] for v in ("png", "width", "height"))
        rows.append(
            dict(
                id=i,
                kind=k,
                ordinal=j,
                **trial,
                parent_p=pre["p"],
                parent_direct=pre["direct"],
                parent_seconds=pre["seconds"] if k != "former" else None,
            )
        )
    state = read(source.OUT)
    assert len(rows) == len(fixed) + state["challenge"]["extra"] + 956 and code == controls()
    scores = save_rows(DATA, rows)
    timing = {}
    for k in ("former", "additional", "book"):
        a = np.array([r["seconds"] for r in rows if r["kind"] == k])
        timing[k] = dict(
            n=len(a), p50_p95_p99=np.quantile(a, [0.5, 0.95, 0.99]).tolist(), rate=len(a) / a.sum()
        )
    cost = receipt(cg, t)
    assert cost["seconds"] < 5400 and not cost["swap_bytes"]
    write(
        OUT,
        dict(
            code=code,
            fit=pin,
            former=source.PLAIN,
            scores=scores,
            n=len(rows),
            threshold=eye.threshold,
            parent_threshold=parent.threshold,
            decision_seconds=timing,
            cost=cost,
        ),
    )
    print(sha(OUT), len(rows), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
