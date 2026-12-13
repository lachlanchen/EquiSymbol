"""One-core CPU memory and latency. Reopen source files and frozen readings."""

from __future__ import annotations
from hashlib import sha256
from collections import Counter
import sys
import os
from time import perf_counter
import resource
from statistics import median

import torch
from radial.stream_brush_field import DeferredReader
from radial.stream_brush import Reader
from research.stream_legend import read, write, sha, EVIDENCE, ROOT
from research.prepare_stream_calligraphy import image_rows, PREP
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_inline import cpu, receipt

STUDY = "handwriting/character"
FOLDER = ROOT / STUDY
HOME = FOLDER / "memory"
OUT = EVIDENCE / STUDY / "memory"
PLAN = OUT / "plan.md"
MODEL = FOLDER / "export/reader.json"
FROZEN = EVIDENCE / "handwriting/transfer/reading/freeze.json"
PRIOR = ROOT / "handwriting/transfer/readings.jsonl.gz"
CARD = "3e9d76aff465c4a960e052949e051d0add7f684a2fc406d070f62ceb293e2ace"
SOURCE = "0db1c02a24f4825ea0419b2c78cd7d25ba390d5b131fd870f67213a27e20d27e"
ARCHIVE = "12d01e9aec0d0b082e7f68cf0809f1efd1686e94d0926a3205f78106fe096642"
CONTRACT = "d31df7fc9a96d6c0a0493a8f211812b9415a8c327cc99052a8b5e417ba12088e"
BACKENDS = {"expanded": Reader, "deferred": DeferredReader}
FILES = [
    __file__,
    "radial/stream_brush_field.py",
    "radial/stream_brush.py",
    "radial/stream_field.py",
    "radial/stream_factor_code.py",
    "research/prepare_stream_calligraphy.py",
]


def bind():
    if not __debug__ or (sha(MODEL), sha(PREP), sha(FROZEN), sha(PLAN)) != (
        CARD,
        SOURCE,
        ARCHIVE,
        CONTRACT,
    ):
        raise ValueError("Missing inputs")
    return dict(
        card=CARD,
        images=SOURCE,
        prior=ARCHIVE,
        plan=CONTRACT,
        code={os.path.basename(x): sha(x) for x in FILES},
    )


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def retained(reader):
    # Count distinct live tensor stores once, including running statistics.
    stores = {}
    for t in [*reader.model.parameters(), *reader.model.buffers(), *vars(reader.grid).values()]:
        if isinstance(t, torch.Tensor):
            store = t.untyped_storage()
            stores[store.data_ptr()] = store.nbytes()
    return dict(
        tensors=len(stores),
        bytes=sum(stores.values()),
        classes=reader.grid.count,
        extent=reader.grid.carrier.extent,
    )


def identity(info):
    return tuple(
        tuple(info[k]) if isinstance(info[k], list) else info[k]
        for k in ("text", "guesses", "decision", "group", "rgba", "size")
    )


def series(reader, probe):
    for _, pic in probe[:4]:
        reader.read(pic)

    def run(n):
        responses = []
        start = perf_counter()
        for j in range(0, len(probe), n):
            responses.extend(reader.batch([im for _, im in probe[j : j + n]]))
        elapsed = perf_counter() - start
        return elapsed, [x.summary() for x in responses]

    log = {}
    picks = {}
    for n, reps in ((1, 3), (32, 5)):
        elapsed = []
        for i in range(reps):
            gap, r = run(n)
            elapsed.append(gap)
            if i:
                assert picks[n] == r
            else:
                picks[n] = r
        log[str(n)] = dict(
            seconds=elapsed, median=median(elapsed), per_image=median(elapsed) / len(probe)
        )
    changed = [
        i for i, (x, y) in enumerate(zip(picks[1], picks[32], strict=True)) if identity(x) != identity(y)
    ]
    return log, picks, changed


def writeout(kind):
    t = perf_counter()
    cg = cpu()
    inputs = bind()
    path = OUT / (kind + ".json")
    if path.exists():
        raise FileExistsError(path)
    HOME.mkdir(exist_ok=True, parents=True)
    initial = rss()
    start = perf_counter()
    camera = BACKENDS[kind].load(MODEL, CARD)
    restore = perf_counter() - start
    peak = rss()
    count = Counter()
    sample = []
    for r, im in image_rows(SOURCE):
        k = r["corpus"]
        if count[k] < 64:
            sample.append((r["sha"], im))
            count[k] += 1
        if sum(count.values()) == 128:
            break
    assert count == dict(bei=64, tie=64)
    times, results, changed = series(camera, sample)
    limit = rss()
    variants = []
    for i in [0, 1, 2, 3, 64, 65, 66, 67]:
        name = camera.letters[
            (camera.letters.index(results[1][i]["guesses"][0]) + 1) % len(camera.letters)
        ]
        v = camera.grid.code(camera.letters.index(name))
        hit = camera.read(sample[i][1], edit=lambda field: field + 96 * v)
        assert hit.guesses[0] == name and hit.summary()["rgba"] == results[1][i]["rgba"]
        variants.append(
            dict(index=i, file=sample[i][0], recipient=sha256(name.encode()).hexdigest(), changed=True)
        )
    seen = save_rows(
        HOME / (kind + ".jsonl.gz"),
        [
            dict(file=f, one=x, many=y)
            for (f, _), x, y in zip(sample, results[1], results[32], strict=True)
        ],
    )
    assert bind() == inputs and not camera.model.training
    write(
        path,
        dict(
            backend=kind,
            inputs=inputs,
            tensors=retained(camera),
            cases=seen,
            restore=restore,
            initial_kib=initial,
            loaded_peak_kib=peak,
            tested_peak_kib=limit,
            process_peak_kib=rss(),
            times=times,
            probes=variants,
            single_differences=changed,
            resources=receipt(cg, t),
        ),
    )
    print(kind, sha(path), restore, peak, limit, retained(camera), changed, times)


def reread(pins):
    models = {}
    trial = {}
    data = {}
    for name, p in zip(BACKENDS, pins, strict=True):
        file = OUT / (name + ".json")
        assert sha(file) == p
        r = read(file)
        assert r["backend"] == name and r["inputs"] == bind()
        data[name] = r
        trial[name] = list(load_rows(HOME / (name + ".jsonl.gz"), r["cases"]))
        assert len(trial[name]) == 128
        models[name] = BACKENDS[name].load(MODEL, CARD)
    return models, trial, data


def delta(x, y):
    return dict(
        guesses=x["guesses"] != y["guesses"],
        difference=max(abs(a - b) for a, b in zip(x["probability"], y["probability"], strict=True)),
        confidence=abs(x["confidence"] - y["confidence"]),
        identity=identity(x) == identity(y),
    )


def readall(first, second):
    t = perf_counter()
    owner = cpu()
    contract = bind()
    path = OUT / "result.json"
    if path.exists():
        raise FileExistsError(path)
    engines, trials, records = reread((first, second))

    def each(data):
        return {r["file"]: r for r in data}

    expanded = each(trials["expanded"])
    deferred = each(trials["deferred"])
    assert expanded.keys() == deferred.keys()
    assert records["expanded"]["probes"] == records["deferred"]["probes"]
    seen = set()
    views = []
    errors = Counter()
    singleton = Counter()
    worst = Counter()
    slabs = []

    def score(batch):
        start = len(views)
        photos = [v[1] for v in batch]
        x, z = (model.batch(photos, field=True) for model in engines.values())
        for j, ((r, im, v), left, right) in enumerate(zip(batch, x, z, strict=True)):
            assert v["index"] == start + j and r["sha"] == v["file"]
            assert left.glyph.rgba == right.glyph.rgba == im.convert("RGBA").tobytes()
            u, w = left.summary(), right.summary()
            assert r["rgba"] == u["rgba"] == w["rgba"] and r["size"] == u["size"] == w["size"]
            entry = dict(
                index=v["index"],
                file=v["file"],
                before=u,
                after=w,
                field=float((left.field - right.field).abs().max()),
                earlier=delta(u, v["reading"]),
                now=delta(u, w),
            )
            worst["field"] = max(worst["field"], entry["field"])
            for label in ("earlier", "now"):
                diff = entry[label]
                errors[label] += not diff["identity"]
                for k in ("difference", "confidence"):
                    worst[label + "_" + k] = max(worst[label + "_" + k], diff[k])
            if v["file"] in expanded:
                a = expanded[v["file"]]
                b = deferred[v["file"]]
                seen.add(v["file"])
                for key, value in (("expanded", a), ("deferred", b)):
                    own = u if key == "expanded" else w
                    for n in ("one", "many"):
                        dx = delta(own, value[n])
                        singleton[key + "_" + n] += not dx["identity"]
                        worst["timed_probability"] = max(worst["timed_probability"], dx["difference"])
                        worst["timed_confidence"] = max(worst["timed_confidence"], dx["confidence"])
            views.append(entry)

    for pair, base in zip(image_rows(SOURCE), load_rows(PRIOR, read(FROZEN)["answers"]), strict=True):
        slabs.append((*pair, base))
        if len(slabs) == 32:
            score(slabs)
            slabs = []
            if len(views) % 640 == 0:
                print("images", len(views), perf_counter() - t, flush=True)
    if slabs:
        score(slabs)
    assert len(views) == 7020 and len(seen) == 128 and contract == bind()
    a = records["expanded"]
    b = records["deferred"]
    checks = dict(
        tensors=b["tensors"]["bytes"] < a["tensors"]["bytes"],
        rss=b["process_peak_kib"] < a["process_peak_kib"],
        parity=errors["now"] == 0 and not sum(singleton.values()),
        edited=all(x["changed"] for x in b["probes"]),
    )
    write(
        path,
        dict(
            bound=contract,
            measurements=dict(expanded=first, deferred=second),
            duplicate_checks=singleton,
            disagreements=errors,
            worst=worst,
            desktop=all(checks.values()),
            checks=checks,
            n=len(views),
            timed=len(seen),
            details=save_rows(HOME / "comparison.jsonl.gz", views),
            resources=receipt(owner, t),
        ),
    )
    print("replay", sha(path), errors, worst, checks, singleton, flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] in BACKENDS:
        writeout(sys.argv[1])
    elif len(sys.argv) == 3:
        readall(*sys.argv[1:])
    else:
        raise ValueError("backend or two release digests required")
