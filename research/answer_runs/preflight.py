"""Reset real optimizer steps and check the answer path at short and long histories."""

import gc
import sys
from time import perf_counter

import torch
from equisymbol.answer_runs.tape import rotary
from equisymbol.phrase_ink import restore, write
from research.phrase_ink import learn, preflight as earlier
from . import study as s, course
from .study import c

CODE = [*course.CODE, s.R / "preflight.py", s.ph.R / "preflight.py"]


@torch.no_grad()
def compare(net, abc, data, ix):
    positive = ix[(ix[:, 0] % 1024 != 0) & (ix[:, 3] >= 3)]
    rows = positive[positive[:, 2].argsort(kind="stable")[[0, len(positive) // 2, -1]]]
    one = earlier.prefixes(net, abc, rows, data)
    # At position one the short prefix must not see the long row's padding.
    texts = [tuple(data[i : i + x].tolist()) for _, i, x, *_ in rows.tolist()]
    log, cache = write.begin(net, texts)
    answer = [int(data[i + x]) for _, i, x, *_ in rows.tolist()]
    proposal, _ = write.after(net, cache, answer)
    more = []
    for i, (h, k) in enumerate(zip(texts, answer, strict=True)):
        current, _ = write.begin(net, [h + (k,)])
        prev, _ = write.begin(net, [h])
        for step, a, v in ((0, prev, log), (1, current, proposal)):
            u = a[0].float()
            w = v[i].float()
            more.append(
                dict(
                    step=step,
                    inputs=len(h),
                    cosine=float(torch.cosine_similarity(u, w, dim=0)),
                    same=bool(u.argmax() == w.argmax()),
                    maximum=float((u - w).abs().max()),
                )
            )
    assert len(more) == 6 and min(x["cosine"] for x in more) > 0.99
    return dict(single=one, mixed=more)


def main(pin):
    t, b = s.begin("preflight", *CODE, c.check(s.path("course"), pin), gpu=True)
    doc = s.read("course", pin)
    ix, data, abc = course.open_data(doc)
    board = s.earlier.energy.energy()
    start = perf_counter()
    net = rotary(restore.restore(abc, seed=s.SEED))
    params = net.count()
    assert params["adapted"] == 1474560
    initial = learn.signature(net)
    before = net.delta_state()
    history = compare(net, abc, data, ix)
    print("restored", initial, round(perf_counter() - start, 3), flush=True)
    failure = []
    for cap in (2048, 1536, 1152):
        try:
            order, plan, checks = earlier.room(net, ix, data, cap)
            break
        except torch.cuda.OutOfMemoryError:
            failure.append(cap)
        net.zero_grad(set_to_none=True)
        net.load_delta(before)
        gc.collect()
        torch.cuda.empty_cache()
    else:
        raise RuntimeError("No group fits")
    assert learn.signature(net) != initial
    net.zero_grad(set_to_none=True)
    net.load_delta(before)
    assert learn.signature(net) == initial
    files = {}
    for name, v in ((learn.ORDER, order), (learn.BATCH, plan)):
        files[name] = c.install(
            s.W / name, lambda f: f.write(v.astype("<i4").tobytes())
        )
    print("reset", cap, len(plan), checks, flush=True)
    s.finish(
        "preflight",
        t,
        b,
        board=board,
        course=pin,
        bank=doc["bank"],
        params=params,
        initial=initial,
        files=files,
        checks=checks,
        cache=history,
        exhausted=failure,
        cap=cap,
        updates=len(plan),
        training=doc["train"],
        base=restore.WEIGHTS,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
