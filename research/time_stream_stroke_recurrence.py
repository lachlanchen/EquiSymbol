"""Time the same 256 real pictures on each eye. Check every response against the frozen study."""

from __future__ import annotations

import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter, perf_counter_ns

import numpy as np
import torch

from radial.stream_typebank import Matcher, Table, pair
from radial.stream_folio import Folio
from research import reserve_stream_stroke_recurrence as data
from research import train_stream_stroke_recurrence as train
from research import emit_stream_stroke_recurrence as emit
from research import grade_stream_stroke_recurrence as grade
from research.stream_runtime import job
from research.stream_legend import sha, write, read
from research.stream_exam_kit import load_rows
from research.emit_stream_inline import cpu, receipt


def step(sync, fn):
    sync()
    start = perf_counter_ns()
    value = fn()
    sync()
    return perf_counter_ns() - start, value


def summary(values, n=256):
    assert len(values) == 6 and min(values) > 0
    return dict(
        warm=values[0],
        sweeps=values[1:],
        median_ns=median(values[1:]),
        us_per_query=median(values[1:]) / n / 1000,
    )


@torch.inference_mode()
def measurements(nets, ref, glyphs, answers, device):
    image = np.stack([pair(g) for g in glyphs.cells])
    assert image.shape == (256, 2, 48, 48)
    batch = torch.tensor(image, dtype=torch.float32, device=device).div_(255)
    sync = torch.cuda.synchronize if device.type == "cuda" else lambda: None
    names = ("small", "large")
    memory = torch.channels_last if device.type == "cuda" else torch.contiguous_format
    models = {name: nets[name].net.eval().to(device=device, memory_format=memory) for name in names}
    records = {}
    for size in (1, 256):
        tracks = {a: [] for a in names}
        signature = {}
        inputs = [x.reshape(-1, 1, 48, 48).contiguous(memory_format=memory) for x in batch.split(size)]
        for i in range(6):
            for name in names[:: 1 if i % 2 == 0 else -1]:
                net = models[name]
                duration, stamps = step(sync, lambda: torch.cat([net(x) for x in inputs], dim=0))
                tracks[name].append(duration)
                assert stamps.shape == (512, 128) and torch.isfinite(stamps).all()
                stamp = stamps.cpu()
                if i:
                    if not torch.equal(signature[name], stamp):
                        raise ArithmeticError("nondeterministic replay")
                else:
                    signature[name] = stamp
        records[str(size)] = {k: summary(track) for k, track in tracks.items()}

    assembly = {}
    if device.type == "cpu":
        keys = {}
        for name in names:
            duration, table = step(sync, lambda: Table(Matcher(models[name]).views(ref)["joint"]))
            assert table.sha == answers["cells"][name]["vectors"]
            keys[name] = table
            assembly[name] = dict(
                prepare_ns=duration,
                stored_bytes=table._keys.numel() * table._keys.element_size(),
                sweeps=[],
            )

        def one(model, table, g):
            view = model.views(Folio((g,)))["joint"]
            got = table.predict(view)
            ids = table.recover(got)
            picked = ref.take(ids)
            page = picked.framed()
            return ids[0], page

        for i in range(6):
            for name in names[:: 1 if i % 2 == 0 else -1]:
                matcher = Matcher(models[name])
                table = keys[name]
                duration, items = step(sync, lambda: [one(matcher, table, g) for g in glyphs.cells])
                assembly[name]["sweeps"].append(duration)
                for j, (position, pixels) in enumerate(items):
                    expected = answers["rows"][j]["arms"][name]["natural"]
                    assert Folio.join([pixels]).cells[0].digest == ref.cells[position].digest
                    if i == 0 and (
                        position != expected["address"]
                        or ref.cells[position].digest != expected["answer"]
                    ):
                        assembly[name].setdefault("batch_changes", []).append(j)
        for k, v in assembly.items():
            v["response"] = summary(v.pop("sweeps"))
            v.setdefault("batch_changes", [])
    return dict(features=records, delivery=assembly)


def main(kind, pin):
    path = data.SOURCE / f"{kind}.json"
    if kind not in ("cpu", "cuda") or path.exists() or sha(grade.OUT) != pin or not __debug__:
        raise ValueError("Check device, one-time report and release")
    t = perf_counter()
    if len(os.sched_getaffinity(0)) != 1 or torch.get_num_threads() != 1:
        raise RuntimeError("pin one CPU")
    if kind == "cpu":
        cg = cpu()
    else:
        cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[
            -1
        ].strip("/")
        if (
            int((cg / "memory.swap.max").read_text()) != 0
            or int((cg / "memory.max").read_text()) > 12 * 2**30
        ):
            raise RuntimeError("memory limits")
    assert sha(emit.FREEZE) == read(grade.OUT)["freeze"]
    freeze = read(emit.FREEZE)
    assert freeze["code"] == emit.method()
    nets, tables, body = emit.restored(freeze["fit"])
    assert emit.BINARY.read_bytes() == body
    del tables
    bank, sources = data.inputs(train.RESERVED)
    glyphs = sources["original"].take(tuple(range(256)))
    rows = [r for r in load_rows(emit.OUTPUT, freeze["ledger"]) if r["panel"] == "original"][:256]
    assert [r["query"] for r in rows] == [g.digest for g in glyphs.cells]
    arguments = (nets, bank, glyphs, dict(cells=freeze["panels"]["original"], rows=rows))
    hardware = {}
    if kind == "cpu":
        results = measurements(*arguments, torch.device("cpu"))
    else:
        with job(fraction=0.46) as owner:
            if owner.world != 1 or "4090" not in torch.cuda.get_device_name():
                raise RuntimeError("hardware")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            results = measurements(*arguments, owner.device)
            hardware["gpu"] = owner.usage()
            assert hardware["gpu"][0]["peak"] <= 12 * 2**30
    hardware.update(
        dict(
            cpu=sorted(os.sched_getaffinity(0)),
            torch=str(torch.__version__),
            invocation=os.environ["INVOCATION_ID"],
        )
    )
    cost = receipt(cg, t)
    assert cost["swap_bytes"] == 0 and cost["seconds"] < 2400
    write(
        path,
        dict(
            kind=kind,
            code=sha(Path(__file__)),
            result=pin,
            inputs=glyphs.fingerprint,
            queries=256,
            views=512,
            order=["small", "large"],
            alternate=True,
            hardware=hardware,
            cost=cost,
            **results,
        ),
    )
    print(sha(path), results, cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
