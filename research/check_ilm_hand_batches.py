"""Probe batch-width and neighbour effects on Qwen vision, with printed sources only."""

from pathlib import Path
from time import perf_counter
import sys

import numpy as np
import torch
from research import emit_ilm_hands as run
from research.stream_legend import sha, write

FILE = run.data.PUB / "batches.json"


def extend(x, v=0):
    n = run.BATCH - len(x)
    return torch.cat((x, x.new_full((n, *x.shape[1:]), v))) if n else x


def metric(a, b):
    assert a.shape == b.shape
    change = (a - b).abs().amax(1)
    cos = torch.nn.functional.cosine_similarity(a, b)
    return dict(
        images=len(a),
        different=int((change > 0).sum()),
        above=int((change >= 0.005).sum()),
        max_abs=float(change.max()),
        min_cos=float(cos.min()),
    )


@torch.inference_mode()
def probe(pin, prior, board):
    s = run.data
    s.authenticate(pin)
    widths = np.fromfile(s.BANK / s.LENS, np.uint8)
    subscript = np.cumsum(np.r_[0, widths[:-1].astype(np.int64)])
    printed = torch.from_numpy(np.fromfile(s.BANK / s.BOOK, np.uint8).reshape((-1, 32, 32))).to(board)
    single = printed[subscript]
    b = run.bindings(pin, prior)
    fn, hardware, validate = run.extract(run.VISION, b, board)
    result = dict(
        prep=pin,
        freeze=prior,
        hardware=hardware,
        inputs={str(k): sha(s.BANK / k) for k in [s.LENS, s.BOOK]},
        check=validate(printed[:32]),
        program=sha(Path(__file__)),
        prior=sha(Path(run.__file__)),
        batch=run.BATCH,
    )
    # Vary the batch length and the other images without changing the compared input.
    for name, source in [("one", single), ("many", printed)]:
        end = source[len(source) // run.BATCH * run.BATCH :]
        cold = fn(end)
        warm = fn(extend(end))
        again = fn(extend(end, 255))
        offset = fn(torch.roll(extend(end), 41, dims=0)).roll(-41, dims=0)
        joined = fn(torch.cat((end, source[: run.BATCH - len(end)])))
        out = dict(
            last=len(end),
            padded=metric(cold, warm[: len(end)]),
            padding_colour=metric(warm[: len(end)], again[: len(end)]),
            offset=metric(warm, offset),
            neighbours=metric(warm[: len(end)], joined[: len(end)]),
        )
        result[name] = out
        print(name, out, flush=True)
    # Compare all One keys with their copies inside differently grouped Many batches.
    reference = run.encode(fn, single)
    one = run.kernel.panel(reference, reference.mean(0, keepdim=True))
    full = run.encode(fn, printed)
    many = full[subscript]
    comparison = run.kernel.panel(many, many.mean(0, keepdim=True))
    drift = metric(one, comparison)
    result["drift"] = drift
    last0 = torch.arange(len(one), device=board) >= len(one) // run.BATCH * run.BATCH
    last1 = torch.tensor(subscript >= len(full) // run.BATCH * run.BATCH, device=board)
    change = (one - comparison).abs().amax(1)
    drift.update(
        max_before_tail=float(change[~(last0 | last1)].max()),
        in_last_single=int((last0 & (change >= 0.005)).sum()),
        in_last_multi=int((last1 & (change >= 0.005)).sum()),
        earlier=int((~(last0 | last1) & (change >= 0.005)).sum()),
    )
    print("drift", drift, flush=True)
    for raw, encoded in [(printed, full), (single, reference)]:
        n = len(raw) % run.BATCH
        encoded[-n:] = fn(extend(raw[-n:]))[:n]
    center = reference.mean(0, keepdim=True)
    same = full[subscript]
    shift = same.mean(0, keepdim=True)
    result["fixed"] = metric(run.kernel.panel(reference, center), run.kernel.panel(same, shift))
    result["center_drift"] = float((shift - center).abs().max())
    print("fixed", result["fixed"], result["center_drift"])
    return result


def main(pin, prior):
    if not __debug__ or FILE.exists() or run.point(run.VISION).exists() or run.FROZEN.exists():
        raise ValueError("Use authentic preclosure data only")
    start = perf_counter()
    run.training.check_limit()
    with run.training.job(0.72) as gpu:
        run.training.only_gpu(gpu)
        result = probe(pin, prior, gpu.device)
        cost = run.training.resources(start)
        assert cost["allocated"] < 18 * 2**30 and cost["wall_seconds"] < 5400 and not cost["swap"]
        write(FILE, dict(**result, cost=cost))
        print(sha(FILE), cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
