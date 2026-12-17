"""Read the untouched page impressions with and without word boundaries."""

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
from research.reading_confirmation.emit import one
from research.context_words import requests as dev
from research.question_change import paths as d
from research.visual_phrases import emit as previous
from research.evidence_geometry import emit as original, requests as q
from . import inputs as c, release

work = original.work


def paths(stage):
    if stage not in ("development", "fresh"):
        raise ValueError(stage)
    return c.PUBLIC / (stage + "-freeze.json"), c.PRIVATE / stage


def archive(stage, kind):
    if kind == "pages":
        return original.archive(stage, kind)
    return paths(stage)[1] / (kind + ".zip")


def binding(stage, models, comparison):
    chain = original.closed(stage, comparison)
    b = chain["bindings"]
    assert b["models"] == c.ORIGINAL
    if stage == "fresh":
        assert list(chain["models"]) == ["bound", "posterior"]
    book = release.verify(models)
    arms = dict(book["models"])
    if stage == "fresh":
        arms.update({a + "_blind": arms[a + "_grid"] for a in c.ARMS})
    return dict(
        stage=stage,
        models=models,
        history=comparison,
        plan=b["plan"],
        protocol=c.DESIGN,
        code=sha(__file__),
        pages=sha(archive(stage, "pages")),
        methods={
            k: dict(inventory=v["inventory"], manifest=v["manifest"], execution="ordinary")
            for k, v in arms.items()
        },
    )


def closed(stage, pin):
    out, folder = paths(stage)
    x = d.read(out, pin)
    b = x["bindings"]
    assert __debug__ and b == binding(stage, b["models"], b["history"])
    assert list(x["models"]) == list(b["methods"])
    assert x["files"] == {f: sha(folder / f) for f in previous.FILES}
    for k, m in x["models"].items():
        expected = dict(b["methods"][k]["inventory"])
        observed = dict(m["inventory"])
        assert observed.pop("auxiliary_bytes") == m["auxiliary_bytes"] > 0
        assert expected.pop("auxiliary_bytes") > 0
        assert observed == expected
    return x


def answers(arm, book, docs, photos, files, owner, t, config):
    gc.collect()
    device = owner.device
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    tic = perf_counter()
    model = release.restore(arm, book, device, capture=True)
    assert model.inventory()["total"] == config["inventory"]["total"]
    assert config["execution"] == "ordinary"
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
def main(stage, models, comparison):
    t = perf_counter()
    base.train.bounds(20, True)
    base.numerical()
    decision = stage == "fresh"
    out, folder = paths(stage)
    if not __debug__ or out.exists() or folder.exists():
        raise FileExistsError("Retain earlier readings")
    b = binding(stage, models, comparison)
    book = read(release.OUT)
    inputs = q if decision else dev
    _, docs = inputs.inputs(b["plan"])
    photos = read(inputs.LEDGER)
    assert len(docs) == len(photos) == (357 if decision else 385)
    assert q.TAKE == dev.TAKE and q.FORMATS == dev.FORMATS
    with TemporaryDirectory(dir=c.PRIVATE) as tmp:
        root = Path(tmp) / "readings"
        root.mkdir()
        pagefile = archive(stage, "pages")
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
            for k, v in reports.items():
                suffix = "lexical" if k.endswith("_lexical") else "grid"
                assert v["lengths"] == reports["answer_" + suffix]["lengths"]
                assert v["errors"] == reports["answer_" + suffix]["errors"]
        for k, values in [("calls.gz", raw), ("clock.gz", clock)]:
            h = save_rows(root / k, values)
            assert values == list(load_rows(root / k, h))
        assert b == binding(stage, models, comparison)
        files = {f: sha(root / f) for f in previous.FILES}
        cost = base.train.guard(t)
        assert cost["wall_seconds"] < 7200 and max(x["peak"] for x in reports.values()) < 19 * 2**30
        root.rename(folder)
        write(out, dict(bindings=b, before=before, models=reports, files=files, cost=cost))
        print("frozen", stage, len(raw), len(clock), sha(out), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
