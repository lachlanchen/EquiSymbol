"""Record each selected bank index without changing the printed answer or its history."""

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys

import numpy as np
import torch

from radial.ilm import print_choice as printer, choices
from research import emit_ilm_external as gen
from research.stream_legend import sha, read, write

PUBLIC = gen.registry.PUBLIC.parent / "choice"
LOCAL = gen.registry.LOCAL / "choice"
FREEZE = PUBLIC / "freeze.json"
AGREED = "97d55deded8c9c1367d4fced7daa59abf4372fb4f30180acfcc5cf8f77b8e9e2"
BASE = "05647037edbebbf58ae2f843a2d91085eba24a5314bd14cfa00516b8c5703d78"
FILES = ("rows.jsonl.gz", "marks.npy", "scores.npy")
RUNS = gen.original


def binding(pin):
    if not __debug__ or pin != BASE or sha(PUBLIC / "protocol.md") != AGREED:
        raise ValueError("Need the protocol and the original release")
    b, q = gen.check(pin)
    return dict(
        external=pin,
        weights=b["model"],
        readout=b["projector"],
        protocol=AGREED,
        code={
            str(Path(p).resolve().relative_to(Path.cwd())): sha(Path(p))
            for p in (
                __file__,
                gen.__file__,
                printer.__file__,
                choices.__file__,
                "radial/stream_print_feedback.py",
                "radial/stream_visible_steps.py",
                "radial/stream_written_cache.py",
                "radial/stream_scalar.py",
            )
        },
    ), q


def records():
    return gen.load_rows(gen.raw("address"), read(gen.release("address"))["file"])


def verify(pin):
    if not __debug__ or sha(FREEZE) != pin:
        raise ValueError("Need the recorded choices")
    f = read(FREEZE)
    links, q = binding(f["bindings"]["external"])
    assert links == f["bindings"] and f["n"] == len(q)
    assert f["files"] == {k: sha(LOCAL / k) for k in FILES}
    return f, q


def produce(pen, items, cache):
    slots = [None] * len(items)
    for ids in RUNS.batch(items):
        logged = []

        def log(model, x, y):
            logged.append(y.detach())

        hook = pen.readout.net.register_forward_hook(log)
        try:
            with pen.capture.record() as seen:
                seq = cache.write_batch(
                    pen.writer,
                    [items[i].page for i in ids],
                    maximum=items[ids[0]].limit,
                    width=RUNS.OPTIONS["width"],
                )
        finally:
            hook.remove()
        assert len(logged) == len(seen)
        raw = torch.stack([r for r, _, _ in seen], dim=1).cpu().numpy()
        scores = torch.stack(logged, dim=1).cpu().numpy()
        assert scores.shape == (len(ids), len(seen), 341) and scores.dtype == np.float32
        assert raw.shape == (len(ids), len(seen), 256) and raw.dtype == np.uint8
        for j, (i, a, choices_at_steps) in enumerate(
            zip(ids, seq, printer.audit_rows(seen), strict=True)
        ):
            events = a.trace()
            index, ties = printer.emitted(events, choices_at_steps)
            stamps = [step for step, event in enumerate(events) if event["verb"] == gen.record.DRAW]
            packet = pen.choice_bank.pack(a.cells, index)
            assert pen.choice_bank.unpack(a.cells, packet) == index
            facts = dict(
                id=items[i].uid,
                pack=packet.hex(),
                selected=index,
                tied=ties,
                ties=[choices_at_steps[step][1] for step in stamps],
                size=asdict(pen.choice_bank.size(a.cells, index)),
            )
            assert slots[i] is None
            slots[i] = facts, raw[j, stamps], scores[j, stamps], gen.record.write(items[i].page, a)
    yield from slots


def main(pin):
    started = perf_counter()
    if FREEZE.exists() or LOCAL.exists():
        raise FileExistsError(LOCAL)
    b, prompts = binding(pin)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    with RUNS.job(0.70) as gpu, torch.inference_mode(), TemporaryDirectory(dir=LOCAL.parent) as root:
        assert gpu.world == 1
        start = RUNS.energy(gpu.gpus)
        pen = printer.ChoicePen(device=gpu.device)
        digest = pen.choice_bank.digest.hex()
        opts = RUNS.OPTIONS
        cache = RUNS.CameraCache(
            pen.writer.camera, capacity=opts["cache_bytes"], maximum=opts["max_items"]
        )
        previous = iter(records())
        marks = []
        scores = []
        identities = []
        torch.cuda.synchronize()
        setup = perf_counter() - started
        for i in range(0, len(prompts), opts["lookahead"]):
            pages = list(map(gen.page, prompts[i : i + opts["lookahead"]]))
            for f, x, y, w in produce(pen, pages, cache):
                if next(previous) != dict(id=f["id"], reply=w):
                    raise ArithmeticError("Replay changed a frozen event or stroke")
                identities.append(f)
                marks.append(x)
                scores.append(y)
        assert next(previous, None) is None and len(prompts) == len(identities)
        torch.cuda.synchronize()
        compute = perf_counter() - started - setup
        tmp = Path(root) / "records"
        tmp.mkdir()
        gen.save_rows(tmp / FILES[0], identities)
        for f, rows in zip(FILES[1:], (marks, scores), strict=True):
            np.save(tmp / f, np.concatenate(rows), allow_pickle=False)
        files = {k: sha(tmp / k) for k in FILES}
        assert binding(pin)[0] == b
        energy = RUNS.energy(gpu.gpus)
        cost = RUNS.resources(started)
        assert (
            cost["allocated"] < 18 * 2**30
            and not cost["swap"]
            and cost["cgroup_peak"] < 12 * 2**30
            and cost["wall_seconds"] < 3600
        )
        tmp.rename(LOCAL)
        write(
            FREEZE,
            dict(
                bindings=b,
                files=files,
                bank=digest,
                n=len(prompts),
                checked_equal=len(identities),
                setup=setup,
                compute=compute,
                drawn=sum(map(len, marks)),
                cost=cost,
                energy_mJ=[start, energy],
            ),
        )
        print(sha(FREEZE), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
