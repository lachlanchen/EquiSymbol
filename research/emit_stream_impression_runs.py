"""Compute all uncertain-impression answers before the source-mask join."""

from collections import Counter, defaultdict
from hashlib import sha256
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
import json
import sys
from research import reserve_stream_impression_runs as src
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, sha, write
from research.emit_stream_inline import cpu, receipt

app = src.app
METHODS = app.METHODS
STUDY = src.PUBLIC.parent
OUT = src.PUBLIC / "freeze.json"
DIR = src.PRIVATE / "answers"
SCRIPT = "research/emit_stream_impression_runs.py"


def bind(data, model, parity):
    info = src.verify(data)
    assert info["counts"]["supported"] == 688
    report = read(STUDY / "cpu/parity.json")
    if not parity or sha(STUDY / "cpu/parity.json") != parity:
        raise ValueError("Require the measured CPU reader")
    assert sha(STUDY / "freeze.json") == report["bindings"]["replies"]
    assert model == read(STUDY / "freeze.json")["bindings"]["terminals"]["fits"]["shift"]
    assert model == sha(STUDY / "find-shift.json")
    fit = read(STUDY / "find-shift.json")
    assert sha(fit["file"]) == fit["weights"]
    return dict(inputs=data, fit=model, cpu=parity, implementation=sha(SCRIPT))


def render(z, seen, answer):
    images = []
    for b in answer.pictures.pages():
        key = sha256(b).hexdigest()
        if key not in seen:
            seen.add(key)
            z.writestr(key, b)
        images.append(key)
    return dict(
        address=answer.coordinate.hex(),
        start=answer.start,
        stop=answer.stop,
        pixels=answer.pictures.fingerprint,
        frames=images,
        probability=answer.probability,
        alternative=answer.alternative,
    )


def collect(engine, store, source_pin):
    rows = []
    tally = Counter()
    used = set()
    costs = defaultdict(float)
    order = sha256()
    for i, (source, q, p) in enumerate(src.cases(engine.shaper)):
        assert source["problem"] is None and source["photo"] == i // 2 and source["slot"] == i % 2
        order.update(json.dumps(source, sort_keys=True).encode() + b"\n")
        t = perf_counter()
        states = engine.measurements(q, p)
        costs["features"] += perf_counter() - t
        shift = i % len(METHODS)
        entry = {}
        delta = states.difference()
        tally["changed_features"] += delta["fields"] > 0
        for key in METHODS[shift:] + METHODS[:shift]:
            t = perf_counter()
            scores = engine.selector.logits(states.view(key))
            answer = app.fast.decode(scores, p.source)
            costs[key] += perf_counter() - t
            assert answer.pictures == p.source.take(range(answer.start, answer.stop))
            entry[key] = dict(render(store, used, answer), scores=sha256(scores.tobytes()).hexdigest())
            tally["answers"] += 1
        rows.append(dict(source=source, difference=delta, answers=entry))
        if i % 128 == 0:
            print(i, flush=True)
    assert tally["answers"] == 4128 and len(rows) == 688 and order.hexdigest() == read(src.OUT)["order"]
    assert sha(src.OUT) == source_pin
    return rows, dict(measured=tally, seconds=costs, frames=len(used))


def main(data, fit, cpu_pin):
    t0 = perf_counter()
    cg = cpu()
    if DIR.exists() or OUT.exists():
        raise FileExistsError("Do not overwrite")
    bound = bind(data, fit, cpu_pin)
    t = perf_counter()
    model = app.Reader.load(fit)
    restore = perf_counter() - t
    lib = model.selector.library
    assert lib.digest == read(STUDY / "cpu/parity.json")["compiled"]
    src.PRIVATE.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=src.PRIVATE) as td:
        path = Path(td) / "answers"
        path.mkdir()
        with ZipFile(path / "frames.zip", "x") as z:
            rows, measurements = collect(model, z, data)
        save_rows(path / "rows.jsonl.gz", rows)
        files = {p.name: sha(p) for p in sorted(path.iterdir())}
        assert bind(data, fit, cpu_pin) == bound
        cost = receipt(cg, t0)
        assert not cost["swap_bytes"] and cost["seconds"] < 5400
        path.rename(DIR)
        write(
            OUT,
            dict(
                bindings=bound,
                files=files,
                results=measurements,
                selector=app.fast.PARAMETERS,
                restore=restore,
                compiled=lib.digest,
                cost=cost,
            ),
        )
    print(sha(OUT), measurements, cost)


def verify(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Require the original complete output")
    x = read(OUT)
    b = x["bindings"]
    assert b == bind(b["inputs"], b["fit"], b["cpu"])
    assert {p.name: sha(p) for p in DIR.iterdir()} == x["files"]
    return x, list(load_rows(DIR / "rows.jsonl.gz", x["files"]["rows.jsonl.gz"]))


if __name__ == "__main__":
    main(*sys.argv[1:])
