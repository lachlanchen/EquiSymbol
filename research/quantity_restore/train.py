"""Apply the existing mask-aware restore to the final two fitted readers.

Preserve the original Result training pass. Calculation runs the identical
optimization loop and both restores check all six probes on CPU.
"""

import ast
import inspect
from pathlib import Path
import traceback
import sys
from time import perf_counter
import torch
import numpy as np
from safetensors.torch import save, load_file
from research.answer_address import train as old
from research.answer_address.restore import reproduce
from research.reading_quantities import train, learning as learn, study as s
from research.reading_quantities.train import (
    parameters,
    signature,
    check_costs,
    write_order,
)
from research.reading_quantities.study import c

ATTEMPT = "456939355b7d7e57e2166e810bbae4ca46bb1b64a16897947b36aaf231ca5244"


def steps_match():
    def body(fn):
        block = ast.parse(inspect.getsource(fn)).body[0].body
        start = next(
            i
            for i, z in enumerate(block)
            if ast.unparse(z).startswith("opt = learn.optimizer(net)")
        )
        stop = next(
            i
            for i, z in enumerate(block)
            if ast.unparse(z).startswith("files[model] = ")
        )
        return [ast.dump(z) for z in block[start : stop + 1]]

    return body(fit) == body(train.main)


def structure(files, info, visits):
    return (
        files[next(k for k in files if k.endswith("-batches.bin"))] == info["digest"]
        and [int(x.sum()) for x in visits] == info["presented"]
        and all(
            (row == n).all() for row, n in zip(visits, (1, 1, s.EPOCHS), strict=True)
        )
    )


def fit(steps, lessons, net, arm, pilot, info):
    assert arm == s.ARMS[1]
    opt = learn.optimizer(net)
    log = torch.empty((len(steps), 6), device="cuda")
    visits = [np.zeros(x.n, dtype=np.int32) for x in lessons]
    trace = arm + "-updates.npy"
    model = arm + ".safetensors"
    stamp = arm + "-batches.bin"
    assert all(not (s.W / k).exists() for k in [trace, model, stamp])
    files = {stamp: c.install(s.W / stamp, lambda f: write_order(f, steps))}
    assert files[stamp] == info["digest"]
    torch.cuda.synchronize()
    start = perf_counter()
    count = at = 0
    for i, z in enumerate(steps):
        log[i] = learn.update(arm, net, opt, lessons, z, i, len(steps))
        visits[z.part][z.batch.documents] += 1
        count += len(z.batch.documents)
        if not i or (i + 1) % 384 == 0 or i + 1 == len(steps):
            stats = check_costs(log[at : i + 1])
            print(
                arm,
                i + 1,
                len(steps),
                round(perf_counter() - start, 2),
                round(float(stats[:, 0].sum()) / count, 5),
                round(float(stats[:, 2].max()), 4),
                flush=True,
            )
            at = i + 1
            count = 0
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    assert all(
        (row == n).all() for row, n in zip(visits, (1, 1, s.EPOCHS), strict=True)
    )
    assert all(torch.isfinite(x).all() for x in net.parameters())
    assert [int(x.sum()) for x in visits] == info["presented"]
    store = check_costs(log)
    net.eval().cpu()
    terminal = signature(net)
    assert terminal != pilot["initial"]
    files[trace] = c.install(
        s.W / trace, lambda f: np.save(f, store, allow_pickle=False)
    )
    files[model] = c.install(s.W / model, lambda f: f.write(save(net.state_dict())))
    return files, store, terminal, visits, elapsed


def recover(steps, lessons, net, arm, pilot, attempt):
    assert arm == s.ARMS[0] == attempt["stage"]
    service = attempt["service"]
    assert service["MemorySwapPeak"] == service["MemorySwapMax"] == "0"
    assert attempt["failure"] == c.sha(Path(old.__file__))
    for name in attempt["files"]:
        s.file(attempt, name)
    store = check_costs(
        torch.from_numpy(
            np.load(s.file(attempt, arm + "-updates.npy"), allow_pickle=False)
        )
    )
    assert store.shape == (len(steps), 6)
    net.load_state_dict(
        load_file(str(s.file(attempt, arm + ".safetensors"))), strict=True
    )
    net.eval().cpu()
    assert all(torch.isfinite(t).all() for t in net.parameters())
    terminal = signature(net)
    assert pilot["initial"] != terminal == attempt["terminal"]
    try:
        old.reproduce(lessons, net, net)
    except AssertionError as exc:
        site = traceback.extract_tb(exc.__traceback__)[-1]
        assert (
            site.lineno == attempt["line"]
            and Path(site.filename).resolve() == Path(old.__file__).resolve()
        )
    else:
        raise AssertionError("The obsolete check no longer fails")
    lines = (
        c.check(s.W.parent / (attempt["unit"] + ".log"), attempt["log_sha256"])
        .read_text()
        .splitlines()
    )
    marks = [x.split() for x in lines if x.startswith(arm + " ")]
    assert " ".join(marks[-1]) == attempt["final_print"]
    visits = [np.zeros(x.n, dtype=np.int32) for x in lessons]
    begin = 0
    for name, tick, size, seconds, loss, norm in marks:
        end = int(tick)
        assert name == arm and int(size) == len(steps) and begin < end <= len(steps)
        n = 0
        for z in steps[begin:end]:
            visits[z.part][z.batch.documents] += 1
            n += len(z.batch.documents)
        chunk = store[begin:end]
        assert float(loss) == round(float(chunk[:, 0].sum()) / n, 5)
        assert float(norm) == round(float(chunk[:, 2].max()), 4)
        begin = end
    assert begin == len(steps)
    return attempt["files"], store, terminal, visits, float(marks[-1][3])


def main(arm, pin, *previous):
    assert __debug__
    assert arm in s.ARMS
    tick, b = s.begin(
        arm,
        *learn.dependencies(),
        Path(__file__).relative_to(Path.cwd()),
        s.path("interruption"),
        "research/answer_address/restore.py",
        "radial/stream_image_pointer.py",
        s.path("preflight"),
        *[s.path(k) for k in s.ARMS[: s.ARMS.index(arm)]],
        gpu=True,
    )
    attempt = c.read(s.path("interruption"), ATTEMPT)
    assert (
        attempt["train"] == c.sha(Path(train.__file__)) and attempt["preflight"] == pin
    )
    board = s.energy.energy()
    pilot = s.read("preflight", pin)
    for k, h in zip(s.ARMS[: s.ARMS.index(arm)], previous, strict=True):
        parent = s.read(k, h)
        assert (
            parent["verified"]
            and parent["preflight"] == pin
            and parent["plan"] == pilot["plan"]
        )
        for f in parent["files"]:
            s.file(parent, f)
    assert pilot["verified"]
    lessons, steps, info = learn.schedule(pilot["course"])
    net = learn.initial()
    assert info == pilot["plan"] and signature(net) == pilot["initial"]
    assert parameters(net) == pilot["parameters"]
    assert steps_match()
    if arm == s.ARMS[0]:
        files, store, terminal, visits, elapsed = recover(
            steps, lessons, net, arm, pilot, attempt
        )
    else:
        files, store, terminal, visits, elapsed = fit(
            steps, lessons, net, arm, pilot, info
        )
    assert structure(files, info, visits)
    model = arm + ".safetensors"
    check = learn.initial("cpu")
    check.load_state_dict(
        load_file(str(c.check(s.W / model, files[model]))), strict=True
    )
    assert signature(check) == terminal
    replay, counts, error = reproduce(lessons, net, check.eval())
    report = []
    for k, n in enumerate(info["presented"]):
        part = store[[z.part == k for z in steps]]
        prob = part[:, 3:].sum(0, dtype="f8") / n
        assert abs(prob.sum() - 1) < 1e-5
        report.append(
            dict(
                updates=len(part),
                mean_loss=float(part[:, 0].sum(dtype="f8") / n),
                max_loss=float(part[:, 1].max()),
                action_mass=prob.tolist(),
            )
        )
    s.finish(
        arm,
        tick,
        b,
        board=board,
        course=pilot["course"],
        preflight=pin,
        previous=list(previous),
        parameters=parameters(net),
        initial=pilot["initial"],
        terminal=terminal,
        plan=info,
        seconds=elapsed,
        files=files,
        visits=[int(x.sum()) for x in visits],
        training=report,
        restored=replay,
        impossible=counts,
        normalization_error=error,
        correction=ATTEMPT,
        recovered=arm == s.ARMS[0],
        board_scope="restore only" if arm == s.ARMS[0] else "fit through replay",
        trace=["total_loss", "max_loss", "grad_norm", "quote", "number", "empty"],
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
