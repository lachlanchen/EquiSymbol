"""One serial request at a time, including new optical inference on repeated pages."""

from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
import gc
import sys

import torch

from research.visual_reading import emit as base
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write

from itertools import product
from hashlib import sha256
from zipfile import ZIP_STORED

from research.reading_confirmation.emit import one
from research.context_words import requests as dev
from research.question_change import paths as d
from research.visual_phrases import emit as previous, release as original, grade as baseline

from . import release, reserve as r, requests as q

HISTORY = "1e9892c9c4fce017d0f3db5af912f37b137412867d28162621f2c33e4a8a1f5d"
STUDY = "0ce05cb2bdad284912fae963fbd93461b806ba9d61e53371baab78a8a0297635"
CODE = sorted(
    {
        *base.CODE,
        "research/visual_uncertainty/emit.py",
        "research/reading_confirmation/emit.py",
        "research/visual_phrases/emit.py",
        "research/evidence_geometry/emit.py",
        "research/evidence_geometry/requests.py",
    }
)


def paths(stage):
    if stage not in ("development", "fresh"):
        raise ValueError(stage)
    return r.PUBLIC / (stage + "-freeze.json"), r.PRIVATE / stage


def archive(stage, kind):
    if stage == "development" and kind == "pages":
        return previous.PAGES
    return paths(stage)[1] / (kind + ".zip")


def history():
    ticket = d.read(baseline.OUT, HISTORY)
    assert {k: sha(k) for k in ticket["code"]} == ticket["code"]
    x = d.read(previous.OUT, ticket["inputs"][0])
    assert x["bindings"]["plan"] == STUDY == sha(dev.OUT)
    assert x["bindings"]["models"] == release.REFERENCE
    assert x["bindings"]["pages"] == sha(previous.PAGES)
    return ticket


def binding(models, decision=None, acceleration=None):
    book = release.verify(models)
    code = {k: sha(k) for k in CODE}
    if (acceleration is None) != (decision is None):
        raise ValueError("Choose the execution before answering the independent questions")
    if decision is None:
        history()
        ways = {k: "ordinary" for k in release.ARMS}
        plan = STUDY
        chosen = book["models"]
    else:
        from . import selection, execution

        ways = execution.verify(acceleration, decision)
        code["research/evidence_geometry/execution.py"] = sha(execution.__file__)

        x = selection.verify(decision)
        assert x["release"] == models
        plan = release.PLAN
        chosen = {
            "bound": d.read(original.OUT, release.REFERENCE)["models"]["bound"],
            x["short"]: book["models"][x["short"]],
        }
        code["research/evidence_geometry/selection.py"] = sha(selection.__file__)
    return dict(
        models=models,
        decision=decision,
        acceleration=acceleration,
        plan=plan,
        methods={
            k: dict(execution=ways[k], inventory=v["inventory"], manifest=v["manifest"])
            for k, v in chosen.items()
        },
        code=code,
        history=HISTORY,
        study=r.DESIGN,
    )


def closed(stage, pin):
    if not __debug__:
        raise ValueError("Require integrity checks")
    out, folder = paths(stage)
    x = d.read(out, pin)
    b = x["bindings"]
    assert (stage == "development") == (b["decision"] is None)
    assert binding(b["models"], b["decision"], b["acceleration"]) == b
    files = previous.FILES if stage == "development" else base.FILES
    assert x["files"] == {f: sha(folder / f) for f in files}
    assert list(x["models"]) == list(b["methods"])
    for k, m in x["models"].items():
        assert m["inventory"]["total"] == b["methods"][k]["inventory"]["total"]
    return x


def work(docs, photos, arm):
    counts = Counter()
    for j, (doc, photo) in enumerate(zip(docs, photos, strict=True)):
        assert doc["id"] == photo["id"]
        k = doc["key"]
        timed = counts[k] < q.TAKE
        counts[k] += 1
        for slot, v, condition in product((0, 1), r.VIEWS, base.large.ASK):
            yield dict(
                id=doc["id"],
                key=k,
                ordinal=j,
                slot=slot,
                condition=condition,
                camera=arm,
                format=v,
                clock=timed and condition == "aligned",
                raster=photo[v],
                question=sha256(doc["questions"][slot].encode("utf8")).hexdigest(),
            )


def answers(arm, book, docs, photos, files, owner, t, config):
    gc.collect()
    device = owner.device
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    tic = perf_counter()
    model = release.restore(arm, book, device, capture=True)
    assert model.inventory()["total"] == config["inventory"]["total"]
    if config.get("execution", "ordinary") != "ordinary":
        from .execution import deploy

        model = deploy(model, config["execution"])
    inventory = model.inventory()
    register = base.hash_cells(model.register)
    aux = model.aux_bytes
    torch.cuda.synchronize(device)
    seconds = perf_counter() - tic
    assert inventory["total"] == config["inventory"]["total"]
    print("ready", arm, seconds, flush=True)
    rows = []
    checks = {}
    method = "runs"
    lengths = []

    def run(meta):
        return one(method, model, meta, docs, files, checks, device)

    before = base.train.energy(owner.gpus)
    for no, meta in enumerate(work(docs, photos, arm), 1):
        model.attention.last_layout = None
        rows.append(run(meta))
        if model.attention.last_layout is not None:
            n, groups = model.attention.last_layout
            lengths.append((meta["condition"], n, groups))
        else:
            assert rows[-1]["reply"]["error"]
        if no % 256 == 0:
            print(arm, no, round(perf_counter() - t, 2), flush=True)
    aligned = []
    for step, i in q.sweeps(rows):
        src = rows[i]
        meta = {k: v for k, v in src.items() if k not in ("ns", "physical", "reply")}
        # Time from bytes on every invocation. Only the receipts are reused.
        item = run(meta)
        ok = item["reply"] == src["reply"]
        aligned.append(
            dict(
                sweep=step,
                camera=arm,
                index=i,
                verified=ok,
                ns=item["ns"],
                physical=item["physical"],
                difference=None if ok else item["reply"],
            )
        )
    end = base.train.energy(owner.gpus)
    costs = base.train.guard(t)
    assert len(rows) == 8 * len(docs) and len(aligned) == q.expected(docs)
    runinfo = dict(
        lengths={k: previous.distribution(lengths, k) for k in base.large.ASK},
        energy=[before, end],
        calls=len(rows),
        timed=len(aligned),
        inventory=inventory,
        register=register,
        load=seconds,
        peak=costs["allocated"],
        reserved=costs["reserved"],
        auxiliary_bytes=aux,
        execution=config.get("execution", "ordinary"),
        routes=dict(getattr(model, "routes", {})),
        extra_host_bytes=getattr(model, "host_bytes", 0),
        errors=dict(Counter(x["reply"]["error"] or "returned" for x in rows)),
    )
    return rows, aligned, runinfo


@torch.inference_mode()
def main(models, decision=None, acceleration=None):
    t = perf_counter()
    base.train.bounds(20, True)
    base.numerical()
    stage = "fresh" if decision else "development"
    out, folder = paths(stage)
    if not __debug__ or out.exists() or folder.exists():
        raise FileExistsError("Retain earlier readings")
    b = binding(models, decision, acceleration)
    book = read(release.OUT)
    inputs = q if decision else dev
    _, docs = inputs.inputs(b["plan"])
    photos = read(inputs.LEDGER)
    assert len(docs) == len(photos) == (357 if decision else 385)
    assert q.TAKE == dev.TAKE and q.FORMATS == dev.FORMATS
    with TemporaryDirectory(dir=r.PRIVATE) as tmp:
        root = Path(tmp) / "readings"
        root.mkdir()
        pagefile = previous.PAGES
        if decision:
            pagefile = root / "pages.zip"
            with ZipFile(pagefile, "x", compression=ZIP_STORED) as z:
                for key, data in q.page_bytes(docs).items():
                    assert sha256(data).hexdigest() == key
                    z.writestr(key, data)
        raw, clock, reports = [], [], {}
        with base.train.job(0.78) as owner, ExitStack() as stack:
            assert owner.world == 1
            before = base.train.energy(owner.gpus)

            def new(k):
                return stack.enter_context(ZipFile(root / (k + ".zip"), "x", compression=ZIP_DEFLATED))

            files = (stack.enter_context(ZipFile(pagefile)), new("crops"), new("answers"), set(), set())
            for arm, config in b["methods"].items():
                rows, times, info = answers(arm, book, docs, photos, files, owner, t, config)
                raw.extend(rows)
                clock.extend(times)
                reports[arm] = info
            assert len(set(x["register"] for x in reports.values())) == 1
            if not decision:
                original_lengths = reports["deep"]["lengths"]
                assert all(x["lengths"] == original_lengths for x in reports.values())
        for k, values in [("calls.gz", raw), ("clock.gz", clock)]:
            h = save_rows(root / k, values)
            assert values == list(load_rows(root / k, h))
        assert b == binding(models, decision, acceleration)
        files = {f: sha(root / f) for f in (base.FILES if decision else previous.FILES)}
        cost = base.train.guard(t)
        assert cost["wall_seconds"] < 7200
        root.rename(folder)
        write(out, dict(bindings=b, before=before, models=reports, files=files, cost=cost))
        print("frozen", stage, len(raw), len(clock), sha(out), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
