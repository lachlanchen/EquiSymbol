"""Freeze every ranking and visual output before joining relevance."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, perf_counter_ns
from base64 import b64encode
import sys
import numpy as np

from equisymbol import ILM
from radial.ilm import neighbourhood as method
from radial.ilm.quotation import quote
from research import train_ilm_lines as training
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows
from research.emit_stream_inline import cpu, receipt

data = training.roster
DEST = data.LOCAL / "answers"
OUTPUT = data.HOME / "freeze.json"
ARMS = ("ordered", "single", "layout", "blank", "reverse", "first", "backwards", "backwards_single")
CODE = (
    "research/emit_ilm_lines.py",
    "radial/ilm/quotation.py",
    "radial/ilm/language.py",
    "radial/stream_horizon.py",
    "radial/stream_scroll.py",
    "radial/stream_edges.py",
    "radial/stream_folio.py",
)
FILES = {"returned.gz", *(k + ".gz" for k in data.SETS)}


def images(raw):
    return tuple(method.key(g) for g in raw)


def rank(x, nets, totals):
    tic = perf_counter_ns()
    pred = {name: model.predict(x) for name, model in nets.items()}
    totals["model_ns"] += perf_counter_ns() - tic
    return pred


def predictions(query, fields, nets, totals):
    start = perf_counter_ns()
    original = method.features(query, fields)
    totals["measure_ns"] += perf_counter_ns() - start
    p = rank(original, nets, totals)
    m = nets["ordered"]
    p["blank"] = m.predict(method.features((None,) * len(query), fields))
    p["reverse"] = m.predict(method.features(query[::-1], fields))
    p["first"] = np.zeros(len(fields), np.float64)
    inv = method.features(query, fields[::-1])
    assert np.array_equal(inv[::-1, 6:], original[:, 6:])
    p["backwards"] = m.predict(inv)
    p["backwards_single"] = nets["single"].predict(inv)
    return p


def cases(pin, split, totals, returned, nets):
    sensor = ILM()
    for spec, q, p in data.inputs(pin, split):
        record = {k: v for k, v in spec.items() if k not in ("p", "q", "uid")}
        totals["requests"] += 1
        if p is None:
            assert spec["status"] != "ok" and q is None
            yield dict(**record, arms=None)
            continue
        start = perf_counter_ns()
        t = sensor.stream(p)
        question = images(q.cells)
        parts = tuple(images(p.cells[a:b]) for a, b in spec["bounds"])
        totals["key_ns"] += perf_counter_ns() - start
        totals["read"] += 1
        totals["candidates"] += len(parts)
        scores = predictions(question, parts, nets, totals)
        arms = {}
        for arm in ARMS:
            reversed_order = arm.startswith("backwards")
            values = scores[arm]
            rank = np.argsort(-values, kind="stable")
            if reversed_order:
                rank = len(rank) - 1 - rank
                values = values[::-1]
            j = int(rank[0])
            a, b = spec["bounds"][j]
            start = perf_counter_ns()
            receipt = quote(t, a, b)
            if arm == "ordered":
                totals["delivery_ns"] += perf_counter_ns() - start
            original = receipt.visual.fingerprint
            recorded = spec["p"][a:b]
            assert returned.setdefault(original, recorded) == recorded
            assert receipt.visual.cells == p.cells[a:b] and receipt.projection.text is None
            assert receipt.copy.source == t.fingerprint
            arms[arm] = dict(
                order=rank.tolist(),
                scores=values.tolist(),
                packet=b64encode(receipt.copy.packet).decode("ascii"),
                answer=original,
                address=receipt.copy.address,
                start=a,
                end=b,
            )
            totals["answers"] += 1
            totals["returned"] += b - a
        if not totals["requests"] % 400:
            print(split, totals["requests"], flush=True)
        yield dict(**record, page=p.fingerprint, question=q.fingerprint, arms=arms)


def bindings(pin, fit):
    return dict(data=pin, fit=fit, source={k: sha(Path(k)) for k in CODE}, model=sha(training.MODEL))


def sealed(pin):
    if not __debug__ or sha(OUTPUT) != pin:
        raise ValueError("Require the complete answer digest")
    x = read(OUTPUT)
    assert x["bindings"] == bindings(x["bindings"]["data"], x["bindings"]["fit"])
    assert set(x["files"]) == FILES == set(p.name for p in DEST.iterdir())
    assert all(sha(DEST / k) == v for k, v in x["files"].items())
    return x


def main(pin, fit):
    start = perf_counter()
    c = cpu()
    assert __debug__ and not DEST.exists() and not OUTPUT.exists()
    models = training.available(pin, fit)
    meta = data.collected(pin)
    totals = {}
    returned = {}
    with TemporaryDirectory(dir=data.LOCAL) as folder:
        out = Path(folder) / "answers"
        for part in data.SETS:
            r = Counter()
            save_rows(out / (part + ".gz"), cases(pin, part, r, returned, models))
            assert (
                r["requests"] == meta["counts"][part]["requests"]
                and r["read"] == meta["counts"][part]["ok"]
            )
            assert r["answers"] == len(ARMS) * r["read"]
            totals[part] = r
        save_rows(out / "returned.gz", ([k, v] for k, v in returned.items()))
        assert set(p.name for p in out.iterdir()) == FILES
        cost = receipt(c, start)
        record = dict(
            bindings=bindings(pin, fit),
            files={k: sha(out / k) for k in sorted(FILES)},
            counts=totals,
            unique=len(returned),
            cost=cost,
        )
        assert cost["seconds"] < 3600 and cost["swap_bytes"] == 0
        out.rename(DEST)
        write(OUTPUT, record)
        print(sha(OUTPUT), record["unique"], cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
