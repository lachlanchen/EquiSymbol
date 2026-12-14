"""Archive both contextual readers on all pages and the native suppression control."""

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

from safetensors.torch import load_file
from radial.stream_joined_reader import adapt
from radial.stream_joined_ink import Fusion
from research import train_stream_joined_ink as training, emit_stream_script_ink as parent
from research import examine_stream_script_ink as ink, emit_stream_hands as previous
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows, save_rows

run = previous.run
data = previous.data
earlier = previous.earlier
VIEWS = previous.VIEWS
ARMS = ink.ARMS
VARIANTS = (*ARMS, *("suppress-" + a for a in ARMS))
HERE = training.obs.PUBLIC
ROOT = training.obs.LOCAL / "outputs"
OUT = HERE / "freeze.json"
SCRIPT = "research/emit_stream_joined_ink.py"
pages = previous.pages
addresses = previous.addresses
OPTICAL = ink.old.source.SELECTION


BASE = "f83261314fc1c6877ee6ef0193e89aa882a3a09ee8dbb4555c246bc221d2a7e7"


def bindings(dense, field):
    if sha(parent.OUT) != BASE:
        raise ValueError("Require the full original outputs")
    k = read(parent.OUT)["bindings"]
    assert k == parent.bindings(k["isolated"])
    pair = dict(zip(ARMS, (dense, field), strict=True))
    meta = {k: training.sealed(k, v) for k, v in pair.items()}
    assert meta["dense"]["observations"] == meta["field"]["observations"]
    assert meta["dense"]["order"] == meta["field"]["order"]
    return dict(
        original=k["original"],
        prior=BASE,
        selectors=k["selectors"],
        sources=k["sources"],
        optical=OPTICAL,
        fits=pair,
        code={
            s: sha(s)
            for s in (
                SCRIPT,
                parent.SCRIPT,
                training.SOURCE,
                "radial/stream_joined_ink.py",
                "radial/stream_joined_reader.py",
            )
        },
    )


def measures(name):
    return (
        (("native",), {"native.u8", "native.logits"})
        if name.startswith("suppress-")
        else (earlier.ARMS, earlier.MEASURED)
    )


class Trace:
    def __init__(self, file):
        self.file = file
        self.batches = []

    def __call__(self, idx, planes, words, coefficients):
        self.file.write(words.tobytes())
        self.file.write(idx.tobytes())
        self.file.write(coefficients.tobytes())
        self.batches.append(
            dict(
                n=len(idx),
                tiles=len(planes),
                sensor=sha256(planes).hexdigest(),
                index=sha256(idx).hexdigest(),
                reading=sha256(words).hexdigest(),
                gates=sha256(coefficients).hexdigest(),
            )
        )


@torch.inference_mode()
def collect(arm, model, eye, conv, layer, suppress, trace, dev, bank, rows, files, seen, archive):
    t = perf_counter()
    engine = adapt(
        run.Reader.load(arm, model, device=dev, eye=eye), conv, layer, suppress=suppress, emit=trace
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
            if suppress:
                for j, r in enumerate(group):
                    r["words"] = list(state.reading[j])
                    r["layout"] = run.cases.h(state.page.layout[j, : r["cells"]].cpu().numpy().tobytes())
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
    modes, files = measures(name)
    method = name.removeprefix("suppress-")
    conv = ink.reader(method, worker.device)
    layer = Fusion(conv.classes)
    layer.load_state_dict(load_file(str(training.paths(method)[1])), strict=True)
    layer.to(worker.device).eval()
    results = {}
    seen = set()
    with ExitStack() as stack:
        trace = Trace(stack.enter_context((folder / "gates.bin").open("xb")))
        input_images = stack.enter_context(ZipFile(data.LOCAL / "pages.zip"))
        archive = stack.enter_context(ZipFile(folder / "answers.zip", "x"))
        streams = {k: stack.enter_context((folder / k).open("xb")) for k in sorted(files)}
        for arm in modes:
            results[arm] = collect(
                arm,
                keys["selectors"][arm],
                eye,
                conv,
                layer,
                name != method,
                trace if arm == modes[0] else None,
                worker.device,
                input_images,
                rec,
                streams,
                seen,
                archive,
            )
            gc.collect()
            torch.cuda.empty_cache()
    assert all(tuple(r["arms"]) == modes for r in rec)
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
    assert fixed == bindings(*(fixed["fits"][k] for k in ARMS))
    assert set(report["release"]) == set(VARIANTS)
    source = addresses(fixed["sources"])
    runs = {}
    for k, entry in report["release"].items():
        modes, files = measures(k)
        path = ROOT / k
        assets = entry["files"]
        assert set(assets) == files | {"answers.zip", "answers.jsonl.gz", "gates.bin"}
        assert all(sha(path / p) == d for p, d in assets.items())
        outputs = list(load_rows(path / "answers.jsonl.gz", assets["answers.jsonl.gz"]))
        for old, new in zip(source, outputs, strict=True):
            assert all(old[k] == new[k] for k in old)
            assert set(new["arms"]) == set(new["scores"]) == set(new["observations"]) == set(modes)
        assert len(outputs) == entry["n"]
        runs[k] = outputs
    return report, runs


def main(dense, field):
    start = perf_counter()
    if not __debug__ or OUT.exists() or ROOT.exists():
        raise ValueError("Preserve first collection")
    torch.set_num_threads(1)
    run.lens.numerical()
    fixed = bindings(dense, field)
    with run.lens.job(0.76) as worker, TemporaryDirectory(dir=training.obs.LOCAL) as temp:
        before = run.lens.energy(worker.gpus)
        path = Path(temp)
        releases = {name: pass_through(name, fixed, worker, path) for name in VARIANTS}
        last = run.lens.energy(worker.gpus)
        assert fixed == bindings(dense, field)
        report = dict(
            bindings=fixed,
            release=releases,
            energy_before=before,
            energy_after=last,
            cost=training.obs.costs(start),
        )
        path.rename(ROOT)
    write(OUT, report)
    print("terminal", sha(OUT), report["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
