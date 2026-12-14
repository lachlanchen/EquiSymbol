"""Apply each sealed image encoder before the three frozen answer pointers."""

from __future__ import annotations
from collections import Counter
from contextlib import ExitStack
import gc
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import torch

from radial.stream_script_vote import adapt
from research import examine_stream_script_ink as ink, emit_stream_hands as previous
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_excerpts import bound

run = previous.run
data = previous.data
earlier = previous.earlier
VIEWS = previous.VIEWS
ARMS = ink.ARMS
HERE = ink.HERE
ROOT = ink.LOCAL / "outputs"
OUT = HERE / "freeze.json"
SCRIPT = "research/emit_stream_script_ink.py"
pages = previous.pages
addresses = previous.addresses
OPTICAL = ink.old.source.SELECTION


def bindings(pin):
    now = ink.check(pin)
    previous_pin = read(ink.old.OUT)["prior"]
    held = read(previous.OUT)
    assert sha(previous.OUT) == previous_pin
    fixed = held["bindings"]
    assert fixed == previous.contract(fixed["models"], fixed["prior"])
    return dict(
        models=now["bindings"]["models"],
        original=fixed["original"],
        selectors=fixed["selectors"],
        sources=fixed["sources"],
        prior=previous_pin,
        isolated=pin,
        optical=OPTICAL,
        code={
            k: sha(k)
            for k in (
                SCRIPT,
                previous.SCRIPT,
                "radial/stream_script_vote.py",
                "radial/stream_pointer_vision.py",
                "radial/stream_passage_pointer.py",
            )
        },
    )


class Trace:
    def __init__(self, file):
        self.file = file
        self.batches = []

    def __call__(self, idx, planes, before, outputs):
        self.file.write(before.tobytes())
        self.file.write(idx.tobytes())
        self.file.write(outputs.tobytes())
        self.batches.append(
            dict(
                n=len(idx),
                tiles=len(planes),
                sensor=sha256(planes).hexdigest(),
                index=sha256(idx).hexdigest(),
                context=sha256(before).hexdigest(),
                votes=sha256(outputs).hexdigest(),
            )
        )


@torch.inference_mode()
def collect(arm, model, eye, conv, trace, dev, bank, rows, files, seen, archive):
    t = perf_counter()
    engine = adapt(
        run.Reader.load(arm, model, device=dev, eye=eye), conv, emit=trace if arm == "image" else None
    )
    torch.cuda.synchronize()
    ready = perf_counter()
    count = Counter()
    get = pages(bank, engine.joint)
    for i in range(0, len(rows), run.BATCH):
        group = rows[i : i + run.BATCH]
        inputs = [get(item) for item in group]
        for r, (q, s) in zip(group, inputs, strict=True):
            assert len(q) + len(s) == r.setdefault("cells", len(q) + len(s))

        def observe(state, z, omitted):
            assert not omitted
            run.observed(arm, state, z, False, group, rows, files)

        results = engine.predict(inputs, observe=observe, verify=True)[arm]
        for x, y in zip(group, results, strict=True):
            run.persist(arm, y, x, archive, seen, count)
        if i % 300 == 0:
            print(arm, i + len(group), dict(count), round(perf_counter() - t, 2), flush=True)
    torch.cuda.synchronize()
    return dict(load_s=ready - t, seconds=perf_counter() - ready, counts=dict(count))


def pass_through(name, keys, worker, directory):
    folder = directory / name
    folder.mkdir()
    rec = [dict(**x, arms={}, scores={}, observations={}) for x in addresses(keys["sources"])]
    eye = ink.old.sight.OpticalReader.load(OPTICAL, device=worker.device)
    conv = ink.reader(name, worker.device)
    results = {}
    seen = set()
    with ExitStack() as stack:
        trace = Trace(stack.enter_context((folder / "votes.bin").open("xb")))
        input_images = stack.enter_context(ZipFile(data.LOCAL / "pages.zip"))
        archive = stack.enter_context(ZipFile(folder / "answers.zip", "x"))
        streams = {k: stack.enter_context((folder / k).open("xb")) for k in sorted(earlier.MEASURED)}
        for arm in earlier.ARMS:
            results[arm] = collect(
                arm,
                keys["selectors"][arm],
                eye,
                conv,
                trace,
                worker.device,
                input_images,
                rec,
                streams,
                seen,
                archive,
            )
            gc.collect()
            torch.cuda.empty_cache()
    assert all(tuple(r["arms"]) == earlier.ARMS for r in rec)
    save_rows(folder / "answers.jsonl.gz", rec)
    return dict(
        n=len(rec),
        batches=trace.batches,
        results=results,
        distinct=len(seen),
        files={p.name: sha(p) for p in sorted(folder.iterdir())},
    )


def checked(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Authenticate every edition before scoring")
    report = read(OUT)
    fixed = report["bindings"]
    assert fixed == bindings(fixed["isolated"])
    assert set(report["release"]) == set(ARMS)
    source = addresses(fixed["sources"])
    runs = {}
    for k, entry in report["release"].items():
        path = ROOT / k
        assets = entry["files"]
        assert set(assets) == earlier.MEASURED | {"answers.zip", "answers.jsonl.gz", "votes.bin"}
        assert all(sha(path / p) == d for p, d in assets.items())
        outputs = list(load_rows(path / "answers.jsonl.gz", assets["answers.jsonl.gz"]))
        for old, new in zip(source, outputs, strict=True):
            assert all(old[k] == new[k] for k in old)
            assert (
                set(new["arms"]) == set(new["scores"]) == set(new["observations"]) == set(earlier.ARMS)
            )
        assert len(outputs) == entry["n"]
        runs[k] = outputs
    return report, runs


def main(pin):
    start = perf_counter()
    if not __debug__ or OUT.exists() or ROOT.exists():
        raise ValueError("Preserve first collection")
    torch.set_num_threads(1)
    run.lens.numerical()
    fixed = bindings(pin)
    with run.lens.job(0.76) as worker, TemporaryDirectory(dir=ink.LOCAL) as temp:
        before = run.lens.energy(worker.gpus)
        path = Path(temp)
        releases = {name: pass_through(name, fixed, worker, path) for name in ARMS}
        last = run.lens.energy(worker.gpus)
        assert fixed == bindings(pin)
        report = dict(
            bindings=fixed, release=releases, energy_before=before, energy_after=last, cost=bound(start)
        )
        path.rename(ROOT)
    write(OUT, report)
    print("terminal", sha(OUT), report["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
