"""Compare the installed ordinary reader on CPU and the installed Focus reader on CUDA."""

from contextlib import ExitStack, nullcontext
from hashlib import sha256
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter, perf_counter_ns
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED
import gc
import os
import subprocess
import sys

import torch

from research.evidence_geometry import emit as stock, execution
from research.reading_time import stages
from research.stream_legend import sha, write, read
from research.stream_exam_kit import save_rows
from equisymbol.phrase_system import System
from . import pack as p, projection


def paths(mode):
    assert mode in ("cpu", "cuda")
    return p.PUBLIC / (mode + ".json"), p.LOCAL / mode


def bind(mode, pin, pages, questions):
    x = p.selection(pin)
    f = stock.closed("fresh", pages)
    assert f["models"]["bound"]["execution"] == "focus"
    assert f["models"]["bound"]["inventory"]["total"] == 20519132
    assert sha(Path("evidence/stream-v1/first-response/stages.json")) == questions
    files = [
        __file__,
        projection.__file__,
        "equisymbol/alphabet_attention.py",
        p.PUBLIC / "installed.json",
        projection.OUT,
        stock.__file__,
        stock.one.__code__.co_filename,
        execution.__file__,
        stages.__file__,
        p.UNPACKER,
        "research/visual_uncertainty/emit.py",
        "equisymbol/phrase_system.py",
        "equisymbol/focused.py",
        "equisymbol/model.py",
        "research/stream_exam_kit.py",
    ]
    return dict(
        fresh=pages,
        pack=pin,
        questions=questions,
        mode=mode,
        manifest=x["weights"],
        install=x["inventory"],
        execution="ordinary, empty unused value axis" if mode == "cpu" else "focus",
        code={str(Path(k).resolve().relative_to(Path.cwd())): sha(k) for k in files},
    ), f


def offline(dest, release):
    tic = perf_counter()
    env = dict(
        os.environ,
        PYTHONPATH="",
        CUDA_VISIBLE_DEVICES="",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )

    def call(args):
        return subprocess.run(
            [sys.executable, "-B", *map(str, args)],
            cwd=dest.parent,
            env=env,
            check=True,
            stdout=subprocess.PIPE,
            text=True,
            timeout=600,
        ).stdout.strip()

    # Use the single installed image, binding the actual independent installer run.
    receipt = p.PUBLIC / "installed.json"
    assert sha(receipt) == "7ee1380622cf64a1298cea26be3eb79ed60b465c53cca35daf42cb337a004359"
    prior = read(receipt)
    assert prior["pack"] == sha(p.OUT) and prior["projection"] == sha(projection.OUT)
    assert prior["inventory"] == release["inventory"] and prior["installer"] == sha(p.UNPACKER)
    assert read(projection.OUT)["visible_fields_identical"]
    installed = prior["installation_seconds"]
    if not dest.exists():
        assert (
            call(
                [p.UNPACKER.resolve(), p.BUNDLE.resolve(), "--sha256", release["bundle"], "--dest", dest]
            )
            == release["inventory"]
        )
        installed = perf_counter() - tic
    assert not dest.is_symlink() and sha(dest / "inventory.json") == release["inventory"]
    files = {str(k.relative_to(dest)): k.stat().st_size for k in dest.rglob("*") if k.is_file()}
    assert sum(files.values()) == next(
        x["expanded_bytes"] for x in release["profiles"] if x["profile"] == release["chosen"]
    )
    demo = call([dest, "check", release["inventory"]])
    assert sha256(demo.encode()).hexdigest() == prior["verification_sha256"]
    for name, h in read(dest / "inventory.json")["members"].items():
        assert not (dest / name).is_symlink() and sha(dest / name) == h["sha256"]
    return dict(
        installation_seconds=installed,
        verification_sha256=sha256(demo.encode()).hexdigest(),
        installed_bytes=sum(files.values()),
        files=len(files),
    )


def writing(model, archive, marks):
    """First original question of each training page, with no source, in normal visual mode."""
    prompts = list(stages.cases())
    assert len(prompts) == 64
    rows = []
    for j, ((v, i), _, q) in enumerate(prompts[::2]):
        assert j == i and prompts[2 * j + 1][2] == q and v != prompts[2 * j + 1][0][0]
        raw = model.language.prepare(q).working.visual
        tic = perf_counter_ns()
        out = model.language.write(raw, maximum=32, pictures_only=True)
        dt = perf_counter_ns() - tic
        assert out.reply is not None
        data = stock.base.serialize(out.visual)
        key = stock.base.large.put(archive, marks, data)
        rows.append(
            dict(
                ordinal=j,
                prompt=raw.fingerprint,
                stream=key,
                bytes=len(data),
                ns=dt,
                action_count=len(out.visual),
                stop=out.reply.stop,
                status=out.status,
            )
        )
    return rows


@torch.inference_mode()
def read_arm(arm, dest, device, cfg, docs, photos, archive, t0):
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
    start = perf_counter()
    model = System.load(
        dest / cfg["model"], cfg["weights_sha256"], device=device, capture=device.type == "cuda"
    )
    if device.type == "cuda":
        model = execution.deploy(model, "focus")
        torch.cuda.synchronize()
    else:
        model = projection.project(model)
    load_s = perf_counter() - start
    assert model.inventory()["total"] == 20519132
    rows = []
    checks = {}
    for j, case in enumerate(stock.work(docs, photos, arm), 1):
        item = stock.one("runs", model, case, docs, archive, checks, device)
        rows.append(item)
        if j % 128 == 0:
            print(device, arm, j, round(perf_counter() - t0, 3), flush=True)
    assert len(rows) == 2856
    metrics = dict(
        load_s=load_s,
        seconds=sum(x["ns"] for x in rows) / 1e9,
        median_ns=median(x["ns"] for x in rows),
        returned=sum(not x["reply"]["error"] for x in rows),
        peak=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
    )
    assert metrics["peak"] <= 19 * 2**30
    responses = writing(model, archive[2], archive[4]) if device.type == "cpu" else []
    del model
    gc.collect()
    return metrics, rows, responses


def main(mode, pin, pages, questions):
    t = perf_counter()
    cuda = mode == "cuda"
    cg = p.bounds(20 if cuda else 6, cuda)
    stock.base.numerical()
    out, folder = paths(mode)
    assert not out.exists() and not folder.exists()
    links, original = bind(mode, pin, pages, questions)
    _, docs = stock.q.inputs(original["bindings"]["plan"])
    photos = read(stock.q.LEDGER)
    assert len(docs) == len(photos) == 357
    cfg = read(p.START / "inventory.json")
    with TemporaryDirectory(dir=p.LOCAL) as tmp:
        dest = (p.LOCAL / "installation").absolute()
        installation = offline(dest, p.selection(pin))
        print("verified", installation, flush=True)
        root = Path(tmp).resolve() / "records"
        root.mkdir()
        models = {}
        ledger = []
        pen = {}
        session = (
            stock.base.train.job(0.78)
            if cuda
            else nullcontext(SimpleNamespace(device=torch.device("cpu"), world=1))
        )
        with session as owner, ExitStack() as stack:
            assert owner.world == 1

            def table(name):
                return stack.enter_context(
                    ZipFile(root / (name + ".zip"), "x", compression=ZIP_DEFLATED)
                )

            archive = (
                stack.enter_context(ZipFile(stock.archive("fresh", "pages"))),
                table("crops"),
                table("answers"),
                set(),
                set(),
            )
            before = stock.base.train.energy(owner.gpus) if cuda else None
            for arm, parent, params in [
                ("original", p.START, cfg),
                ("travel", dest, read(dest / "inventory.json")),
            ]:
                if arm == "original" and cuda:
                    continue
                cost, rows, pens = read_arm(arm, parent, owner.device, params, docs, photos, archive, t)
                ledger.extend(rows)
                pen[arm] = pens
                models[arm] = cost
            after = stock.base.train.energy(owner.gpus) if cuda else None
        save_rows(root / "calls.gz", ledger)
        write(root / "pen.json", pen)
        files = {k.name: sha(k) for k in root.iterdir()}
        assert links == bind(mode, pin, pages, questions)[0]
        root.rename(folder)
    cost = p.receipt(cg, t)
    assert cost["swap_bytes"] == 0 and cost["seconds"] < 5400
    write(
        out,
        dict(
            bindings=links,
            installation=installation,
            models=models,
            files=files,
            energy=[before, after],
            cost=cost,
        ),
    )
    print("terminal", mode, sha(out), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
