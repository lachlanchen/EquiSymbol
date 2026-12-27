"""Measure complete reads including extraction of the visible answer."""

from time import perf_counter_ns
import sys
import numpy as np
import torch
from equisymbol.branches import forms
from . import study as b, release, reserve
from .study import s, c

SEED = 512053
REPLAYS = 3


def bootstrap(times, draws=10000):
    """Use the same sampled page identities for all repetitions and methods."""
    assert times.shape == (3, 5, 128)
    totals = times.sum(2)
    baseline = np.median(totals, axis=0)
    rng = np.random.Generator(np.random.PCG64(SEED))
    ratios = []
    for i in range(0, draws, 250):
        samples = rng.integers(0, 128, size=(min(draws - i, 250), 128))
        group = times[:, :, samples].sum(axis=3)
        stats = np.median(group, axis=0)
        ratios.append(stats[:1] / stats[1:])
    draws_data = np.concatenate(ratios, axis=1)
    return dict(
        passes=(totals / 1e9).tolist(),
        median=(baseline / 1e9).tolist(),
        intervals={
            k: dict(
                ratio=float(baseline[0] / baseline[i]),
                ci=np.quantile(draws_data[i - 1], [0.025, 0.975]).tolist(),
            )
            for i, k in enumerate(release.MODES)
            if i != 0
        },
    )


def main(pin):
    t, bound = b.begin(
        "timing",
        b.path("write"),
        b.R / "write.py",
        b.R / "timing.py",
        b.R / "reserve.py",
        *release.code(),
        gpu=True,
    )
    d = b.read("write", pin)
    roster = b.read("roster", d["roster"])
    cases = release.questions(d["roster"])
    chosen = reserve.clock(cases)
    assert len(chosen) == 128 and len(set(chosen)) == 128
    assert c.digest(c.orjson.dumps(chosen)) == roster["clock"]
    pages = {
        r["id"]: forms.print_page(r["fields"], 0)[0] for r in cases if r["id"] in chosen
    }
    outside = next(r for r in cases if r["id"] not in chosen)
    test = forms.print_page(outside["fields"], 0)[0]
    prior = {
        r["id"]: r["arms"]
        for r in c.consume(b.W / "predictions.gz", d["files"]["predictions.gz"])
        if r["face"] == 0 and r["id"] in pages
    }
    assert len(prior) == 128
    joint = s.energy()
    readers = release.models(d["roster"], d["fits"])
    times = np.zeros((REPLAYS, 5, len(chosen)), dtype=np.int64)
    order = release.MODES
    controls = []
    detail = []
    for k in order:
        readers[k].read(test)
    torch.cuda.synchronize()
    with torch.inference_mode():
        for j in range(REPLAYS):
            for k in order[2 * j :] + order[: 2 * j]:
                reader = readers[k]
                meter = s.energy()
                answers = []
                for i, ident in enumerate(chosen):
                    image = pages[ident]
                    torch.cuda.synchronize()
                    start = perf_counter_ns()
                    answer = reader.read(image)
                    torch.cuda.synchronize()
                    interval = perf_counter_ns() - start
                    times[j, order.index(k), i] = interval
                    answers.append(answer)
                clock = s.measure(meter)
                controls.append(dict(pass_index=j, mode=k, board=clock))
                for i, (ident, out) in enumerate(zip(chosen, answers, strict=True)):
                    ref = prior[ident][k]
                    assert c.orjson.loads(c.orjson.dumps(out.record)) == {
                        w: r for w, r in ref.items() if w not in ("packet", "answer")
                    }
                    for attr, name in (("payload", "packet"), ("image", "answer")):
                        wire = getattr(out, attr)
                        assert (c.digest(wire) if wire is not None else None) == ref[
                            name
                        ]
                    detail.append(
                        dict(
                            id=ident,
                            pass_index=j,
                            mode=k,
                            ns=int(times[j, order.index(k), i]),
                            reply=ref["answer"],
                        )
                    )
                print(j, k, times[j, order.index(k)].sum() / 1e9, flush=True)
                del answers
    board = s.measure(joint)
    assert (times > 0).all()
    result = bootstrap(times)
    b.emit(
        "timing",
        t,
        bound,
        write=pin,
        matched=len(detail),
        roster=roster["clock"],
        mode_order=order,
        rotations=[order[2 * j :] + order[: 2 * j] for j in range(REPLAYS)],
        completed={
            k: sum(v[k]["stop"] == "complete" for v in prior.values()) for k in order
        },
        work={k: sum(v[k]["work"] for v in prior.values()) for k in order},
        seed=SEED,
        draws=10000,
        stats=result,
        energy=controls,
        board=board,
        times=c.rows(b.W / "times.gz", detail),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
