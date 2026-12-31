"""Complete the terminal Page receipt and train Address with a support-aware restore.

The original fit wrote its final tensors and update ledger, validated their
signature, then rejected exact log zeros. No update in that run is repeated.
"""

import ast
import inspect
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from safetensors.torch import save, load_file
import torch
from equisymbol.addressed_reader import INTERVAL, Reading
from research.paragraph_arithmetic.train import parameters, check_costs
from research.reading_windows.learning import signature
from . import study as s, learning as fit, train
from .study import c

ATTEMPT = "a0df51890bdb2575b275a13bab230d4462860af42bdf4609e5a8f756fe1188b2"


def valid_quote(scores, sizes, bounds, width):
    """Only legal starts whose right edge runs past the reading have -infinity.

    Starts outside the window are overwritten by a finite sentinel in
    addressed_reader.Reader. The inner band uses exact log zero.
    """
    logits = scores.unflatten(1, (-1, width))
    left = torch.arange(logits.size(1))[None, :]
    i = left - sizes[:, :1]
    owned = (i >= bounds[:, :1]) & (i < bounds[:, 1:])
    out = (i < 0)[:, :, None] | (
        (i[:, :, None] + torch.arange(width)) >= sizes[:, 1:2, None]
    )
    mask = owned[:, :, None] & out
    assert torch.equal(torch.isneginf(logits), mask)
    assert torch.isfinite(logits[~mask]).all() and torch.isfinite(logits.exp()).all()
    error = (logits.double().exp().sum((1, 2)) - 1).abs().max().item()
    print("quote", list(logits.shape), int(mask.sum()), "drift", error, flush=True)
    # Match the mass check already used in learning.check on the preflight.
    assert error < 2.0e-5, error
    return int(mask.sum())


@torch.inference_mode()
def reproduce(lessons, net, check):
    rows = []
    counts = []
    drift = []
    for lesson in lessons:
        for i in (0, int(lesson.pages[:, 1].argmax())):
            (field, bounds, q), _ = lesson.packet(lesson.batch([i]))
            args = (
                type(field)(*(x.cpu() for x in field)),
                bounds.cpu(),
                type(q)(*(x.cpu() for x in q)),
            )

            def predict(mod):
                r = mod(*args)
                return (*r.positive, r.log_odds, r.script)

            row = []
            for idx, (x, y) in enumerate(
                zip(predict(net), predict(check), strict=True)
            ):
                assert torch.equal(x, y), (i, idx)
                if idx == Reading._fields.index("log_quote"):
                    counts.append(
                        valid_quote(x.cpu(), args[0].sizes, args[1], INTERVAL)
                    )
                else:
                    assert torch.isfinite(x).all(), (i, idx)
                row.append(c.digest(x.numpy().tobytes()))
            drift.append(
                float(
                    (net(*args).positive.log_quote.double().exp().sum(-1) - 1)
                    .abs()
                    .max()
                )
            )
            rows.append(row)
    assert sum(counts) > 0
    return rows, counts, drift


def loop_tree(fn):
    items = ast.parse(inspect.getsource(fn)).body[0].body
    start = next(
        i
        for i, z in enumerate(items)
        if isinstance(z, ast.Assign)
        and ast.unparse(z).startswith("opt = fit.optimizer(net)")
    )
    end = next(
        i
        for i, z in enumerate(items)
        if i >= start
        and isinstance(z, ast.Assign)
        and ast.unparse(z).startswith("files = ")
    )
    return [ast.dump(z) for z in items[start : end + 1]]


def complete(steps, lessons, net, arm, pre):
    assert arm == "address" and loop_tree(complete) == loop_tree(train.main)
    opt = fit.optimizer(net)
    model = arm + ".safetensors"
    trace = arm + "-updates.npy"
    assert not any((s.W / key).exists() for key in (model, trace))
    log = torch.empty((len(steps), 6), device="cuda")
    visits = [np.zeros(z.n, dtype=np.int32) for z in lessons]
    torch.cuda.synchronize()
    start = perf_counter()
    begin = count = 0
    for i, z in enumerate(steps):
        log[i] = fit.update(net, opt, lessons, z, i, len(steps))
        visits[z.part][z.batch.documents] += 1
        count += len(z.batch.documents)
        if not i or (i + 1) % 768 == 0 or i + 1 == len(steps):
            scan = check_costs(log[begin : i + 1])
            print(
                arm,
                i + 1,
                len(steps),
                round(perf_counter() - start, 1),
                round(float(scan[:, 0].sum() / count), 5),
                round(float(scan[:, 2].max()), 4),
                flush=True,
            )
            begin = i + 1
            count = 0
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    assert all(np.all(v == s.EPOCHS) for v in visits) and all(
        torch.isfinite(v).all() for v in net.parameters()
    )
    log = check_costs(log)
    terminal = signature(net)
    assert terminal != pre["initial"]
    net.eval().cpu()
    files = {
        trace: c.install(s.W / trace, lambda f: np.save(f, log, allow_pickle=False)),
        model: c.install(s.W / model, lambda f: f.write(save(net.state_dict()))),
    }

    return files, log, terminal, visits, elapsed


def recover(steps, lessons, net, arm, pre, attempt):
    assert (
        arm == "page"
        and attempt["stage"] == arm
        and attempt["source"] == c.sha(Path(train.__file__))
    )
    service = attempt["service"]
    assert service["MemorySwapPeak"] == service["MemorySwapMax"] == "0"
    files = attempt["files"]
    trace = arm + "-updates.npy"
    model = arm + ".safetensors"
    ledger = np.load(s.file(attempt, trace), allow_pickle=False)
    log = check_costs(torch.from_numpy(ledger))
    assert log.shape == (len(steps), 6)
    path = s.file(attempt, model)
    net.load_state_dict(load_file(str(path)), strict=True)
    assert all(torch.isfinite(t).all() for t in net.parameters())
    terminal = signature(net)
    assert terminal != pre["initial"]
    net.eval().cpu()

    try:
        train.reproduce(lessons, net, net)
    except AssertionError as exc:
        # With the very same module on both sides the obsolete test fails.
        import traceback

        site = traceback.extract_tb(exc.__traceback__)[-1]
        assert (
            site.lineno == attempt["line"]
            and Path(site.filename).resolve() == Path(train.__file__).resolve()
        )
    else:
        raise AssertionError("Original verification failure not reproduced")
    lines = (
        c.check(s.W.parent / (attempt["unit"] + ".log"), attempt["log_sha256"])
        .read_text()
        .splitlines()
    )
    marks = [line.split() for line in lines if line.startswith("page ")]
    assert " ".join(marks[-1]) == attempt["final_print"]
    begin = 0
    visits = [np.zeros(z.n, dtype=np.int32) for z in lessons]
    for name, last, limit, wall, loss, peak in marks:
        end = int(last)
        assert name == arm and int(limit) == len(steps) and begin < end <= len(steps)
        chunk = log[begin:end]
        n = 0
        for task in steps[begin:end]:
            visits[task.part][task.batch.documents] += 1
            n += len(task.batch.documents)
        assert float(loss) == round(float(chunk[:, 0].sum() / n), 5)
        assert float(peak) == round(float(chunk[:, 2].max()), 4)
        begin = end
    assert begin == len(steps) and all(np.all(row == s.EPOCHS) for row in visits)
    return files, log, terminal, visits, float(wall)


def main(arm, pin, *previous):
    assert __debug__
    assert arm in s.ARMS
    pre = s.read("preflight", pin)
    assert pre["verified"]
    links = [s.path("preflight")]
    for code, digest in zip(s.ARMS[: s.ARMS.index(arm)], previous, strict=True):
        state = s.read(code, digest)
        assert state["verified"] and state["preflight"] == pin
        assert state["plan"] == pre["plan"] and state["initial"] == pre["initial"]
        for name in state["files"]:
            s.file(state, name)
        links.append(s.path(code))

    assert loop_tree(complete) == loop_tree(train.main)
    attempt = c.read(s.path("interruption"), ATTEMPT)
    assert attempt["preflight"] == pin
    links += [
        Path(__file__),
        s.path("interruption"),
        Path("radial/stream_image_pointer.py"),
        Path("tests/test_address_mask.py"),
    ]
    clock, b = s.begin(arm, *fit.dependencies(), *links, gpu=True)
    board = s.energy.energy()
    lessons, steps, cfg = fit.arrange(pre["course"])
    net = fit.initial(arm)
    assert (
        cfg == pre["plan"]
        and signature(net) == pre["initial"]
        and parameters(net) == pre["parameters"]
    )

    model = arm + ".safetensors"
    if arm == "page":
        files, log, terminal, visits, elapsed = recover(
            steps, lessons, net, arm, pre, attempt
        )
        completion = dict(
            attempt=ATTEMPT,
            training_invocation=attempt["service"]["InvocationID"],
            scope="cost and board fields cover the restore audit only; seconds is the rounded final fit log; original training resources in interruption.json",
        )
    else:
        files, log, terminal, visits, elapsed = complete(steps, lessons, net, arm, pre)
        completion = dict(scope="whole new fit and restore")
    check = fit.initial(arm, "cpu")
    check.load_state_dict(load_file(str(s.file(dict(files=files), model))), strict=True)
    assert signature(check) == terminal
    restored, mask_counts, drift = reproduce(lessons, net, check.eval())
    reports = []
    lo = 0
    for n in cfg["steps"]:
        span = log[lo : lo + n]
        epoch = []
        for j, lesson in enumerate(lessons):
            chunk = span[np.array([z.part == j for z in steps[lo : lo + n]])]
            masses = chunk[:, 3:].sum(axis=0, dtype="f8") / lesson.n
            assert abs(masses.sum() - 1) < 1e-5
            epoch.append(
                dict(
                    batch_count=len(chunk),
                    mean_loss=float(chunk[:, 0].sum(dtype="f8") / lesson.n),
                    maximum=float(chunk[:, 1].max()),
                    peak_grad=float(chunk[:, 2].max()),
                    action_mass=masses.tolist(),
                )
            )
        reports.append(epoch)
        lo += n
    assert lo == len(steps)
    s.finish(
        arm,
        clock,
        b,
        board=board,
        preflight=pin,
        previous=previous,
        course=pre["course"],
        verified=True,
        plan=cfg,
        initial=pre["initial"],
        terminal=terminal,
        parameters=pre["parameters"],
        files=files,
        seconds=elapsed,
        presentations=[int(v.sum()) for v in visits],
        restored=restored,
        log_zero_quote_counts=mask_counts,
        quote_normalization_errors=drift,
        completion=completion,
        epochs=reports,
        trace=["total_loss", "max_loss", "gradient_norm", "quote", "number", "empty"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
