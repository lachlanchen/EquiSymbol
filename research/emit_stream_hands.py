"""Keep the three selectors fixed. Change only the weights estimating a spelling."""

from __future__ import annotations
from collections import Counter
from contextlib import ExitStack
import gc
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import torch

from radial.stream_hand_reading import reader
from research import train_stream_hands as train, emit_stream_editions as earlier
from research.stream_legend import read, sha, write
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_excerpts import bound

run = earlier.run
data = earlier.source
HERE = train.FOLDER
OUT = HERE / "freeze.json"
ROOT = train.LOCAL / "outputs"
SCRIPT = "research/emit_stream_hands.py"
VIEWS = ("mixed", *data.EDITIONS)


def contract(models, editions):
    if set(models) != set(train.ARMS) or not editions or sha(earlier.FROZEN) != editions:
        raise ValueError("Include both terminal models and the prior release")
    fits = {arm: train.sealed(arm, models[arm]) for arm in train.ARMS}
    assert (
        fits["hands"]["order"] == fits["print"]["order"]
        and fits["hands"]["observations"] == fits["print"]["observations"]
    )
    original = read(earlier.FROZEN)
    proof = earlier.validate(original["original"])
    assert (
        proof["models"] == original["models"] and original["sources"] == train.sight.source.RESERVATION
    )
    return dict(
        models=models,
        prior=editions,
        original=original["original"],
        selectors=proof["models"],
        sources=original["sources"],
        code={k: sha(k) for k in [SCRIPT, earlier.SCRIPT, "radial/stream_hand_reading.py"]},
    )


def addresses(pin):
    original = data.cases.paragraphs(data.SURFACE)
    records = []
    for item in data.inputs(pin):
        i = item["index"]
        for view in VIEWS:
            if view == "mixed":
                loc = {k: original[i][k] for k in ("question", "source")}
            else:
                loc = item["editions"][view]
            records.append(dict(index=len(records), edition=view, initial=i, **loc))
    assert len(records) == 1032
    return records


def pages(bank, joint):
    originals = data.cases.paragraphs(data.SURFACE)

    def fetch(item):
        if item["edition"] == "mixed":
            row = originals[item["initial"]]
            assert all(row[k] == item[k] for k in ("question", "source"))
            return data.cases.case(joint, row)
        return earlier.fetch(bank, joint, item)

    return fetch


@torch.inference_mode()
def collect(arm, model, eye, dev, bank, rows, files, seen, archive):
    t = perf_counter()
    engine = run.Reader.load(arm, model, device=dev, eye=eye)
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
    eye = reader(name, keys["models"][name], device=worker.device)
    results = {}
    seen = set()
    with ExitStack() as stack:
        input_images = stack.enter_context(ZipFile(data.LOCAL / "pages.zip"))
        archive = stack.enter_context(ZipFile(folder / "answers.zip", "x"))
        streams = {k: stack.enter_context((folder / k).open("xb")) for k in sorted(earlier.MEASURED)}
        for arm in earlier.ARMS:
            results[arm] = collect(
                arm,
                keys["selectors"][arm],
                eye,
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
        results=results,
        distinct=len(seen),
        files={p.name: sha(p) for p in sorted(folder.iterdir())},
    )


def checked(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Authenticate every edition before scoring")
    report = read(OUT)
    fixed = report["bindings"]
    assert fixed == contract(fixed["models"], fixed["prior"])
    assert set(report["release"]) == set(train.ARMS)
    source = addresses(fixed["sources"])
    runs = {}
    for k, entry in report["release"].items():
        path = ROOT / k
        assets = entry["files"]
        assert set(assets) == earlier.MEASURED | {"answers.zip", "answers.jsonl.gz"}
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


def main(control, pen, editions):
    start = perf_counter()
    if not __debug__ or OUT.exists() or ROOT.exists():
        raise ValueError("Preserve first collection")
    torch.set_num_threads(1)
    run.lens.numerical()
    fixed = contract(dict(print=control, hands=pen), editions)
    with run.lens.job(0.776) as worker, TemporaryDirectory(dir=train.LOCAL) as temp:
        before = run.lens.energy(worker.gpus)
        path = Path(temp)
        releases = {name: pass_through(name, fixed, worker, path) for name in train.ARMS}
        last = run.lens.energy(worker.gpus)
        assert fixed == contract(fixed["models"], editions)
        report = dict(
            bindings=fixed, release=releases, energy_before=before, energy_after=last, cost=bound(start)
        )
        path.rename(ROOT)
    write(OUT, report)
    print("terminal", sha(OUT), report["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
