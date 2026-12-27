"""Exercise both document paths, then discard all optimizer state and draws."""

import gc
import sys
import torch
import numpy as np
from equisymbol.document_eye import reader as m, observe as v, overlap as ov
from . import learner as u, pathways as p, study as z
from .study import s


def mock():
    rng = np.random.default_rng(z.SEED)
    ids = rng.integers(0, 7000, size=ov.LIMIT)
    page = v.sharp(ids)
    q = v.sharp(ids[: v.QUERY])
    ref = np.stack([ids, rng.integers(0, 2, size=(len(ids),))], -1)
    return u.package([page], [q], [ref], "cuda")


def try_one(kind, compact, data):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(z.SEED)
    run = u.Session(kind, compact)
    result = []
    real = [data.group([0], f, "cuda") for f in (False, True)]
    for k, sample in enumerate([mock(), *real]):
        metrics, _ = run.step(sample, k + 1, 3)
        assert torch.isfinite(metrics).all() and float(metrics[-1]) > 0
        if not all(t.grad is not None for t in run.parameters):
            raise RuntimeError("Disconnected training graph")
        result.append(metrics.cpu().tolist())

    def output(model):
        return [p.detach().cpu() for p in model.eval()(real[1].data)[:2]]

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        reference = output(run.model)
        fresh = m.PageReader(u.context.Reader(u.a.SIZE)).cuda()
        fresh.load_state_dict(run.model.state_dict())
        assert all(
            torch.equal(a, b) for a, b in zip(reference, output(fresh), strict=True)
        )
        assert all(torch.isfinite(a).all() for a in reference)
    assert run.start != u.digest(run.model)
    return dict(
        start=run.start,
        kind=kind,
        metrics=result,
        peak=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
        restore=True,
        compact=compact,
    )


def main(pin):
    t, bound = p.start(
        "preflight", z.R / "preflight.py", z.R / "streams.py", *p.primary(), gpu=True
    )
    start = s.energy()
    src = u.Data(pin)
    attempts = []
    for option in (False, True):
        success = True
        for kind in p.METHODS:
            print("checking", kind, "recompute", option, flush=True)
            try:
                result = try_one(kind, option, src)
                attempts.append(result)
                if result["peak"] > 18 * 2**30 and not option:
                    success = False
            except torch.cuda.OutOfMemoryError:
                attempts.append(dict(kind=kind, compact=option, oom=True))
                success = False
            if not success:
                break
        if success:
            break
    if not success:
        raise MemoryError("Did not admit a full page")
    assert attempts[-2]["start"] == attempts[-1]["start"]
    counts = [len(groups) for groups in u.schedule(src.lengths, u.BUDGET)]
    z.publish(
        "preflight",
        t,
        bound,
        steps=counts,
        attempts=attempts,
        budget=u.BUDGET,
        compact=option,
        initial=attempts[-1]["start"],
        discarded=True,
        streams=pin,
        measure=s.measure(start),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
