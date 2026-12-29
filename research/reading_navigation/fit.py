"""Two full passes over the same source-addressed lessons for each objective."""

from hashlib import sha256
from time import perf_counter
import sys
import numpy as np
import torch
from safetensors.torch import save

from . import course as k, study as s
from .study import c, o


def freeze(path, net):
    raw = save(
        {
            name: v.detach().cpu().contiguous()
            for name, v in sorted(net.adapted().items())
        }
    )
    return c.install(path, lambda f: f.write(raw))


@torch.no_grad()
def probe(net, basis, inputs, mode):
    net.eval()
    _, _, page, spans = k.score(net, basis, basis[1:].mean(0), inputs, mode)
    return torch.stack([a.float() for a in k.nav.best_route(page, spans)], -1).cpu()


def run(meta, pre, mode):
    table = k.table(meta, "lessons", True)
    room = k.base()
    net, count = k.model(room)
    net.train()
    assert count == pre["parameters"] and k.old.weight_hash(net) == pre["initial"]
    basis = k.state(meta, room)
    assert pre["basis"] == c.digest(basis.cpu().numpy().tobytes())
    mean = basis[1:].mean(0)
    assert len(table) == meta["rows"] and not basis.requires_grad
    reference = k.assemble(table, np.arange(k.BATCH), room.device)
    opt = k.adam(net)
    parameters = list(net.adapted().values())
    stream = sha256()
    info = []
    step = 0
    seen = 0
    records = []
    torch.cuda.synchronize()
    start = perf_counter()
    for epoch in range(1, 1 + k.EPOCHS):
        order = k.sets(table, epoch)
        for pos, idx in enumerate(order):
            stream.update(idx.astype("<i8").tobytes())
            step += 1
            seen += len(idx)
            scale = k.schedule(step, pre["steps"])
            for group in opt.param_groups:
                group["lr"] = scale * group["peak"]
            batch = k.assemble(table, idx, room.device)
            opt.zero_grad(set_to_none=True)
            loss, terms, _, _ = k.score(net, basis, mean, batch, mode)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            opt.step()
            records.append(
                torch.cat(
                    (
                        loss.detach().view(1),
                        norm.detach().view(1),
                        terms.detach().mean(0),
                    )
                )
            )
            if step in (1, 25) or step % 250 == 0 or pos == len(order) - 1:
                measures = torch.stack(records).cpu().numpy()
                assert np.isfinite(measures).all()
                peak = torch.cuda.max_memory_allocated()
                assert peak < 23.5 * (1 << 30)
                elapsed = perf_counter() - start
                row = dict(
                    step=step,
                    epoch=epoch,
                    seen=seen,
                    seconds=elapsed,
                    scale=scale,
                    peak=peak,
                    batches=len(records),
                    means=measures.mean(axis=0, dtype=np.float64).tolist(),
                    maximum_grad=float(measures[:, 1].max()),
                )
                print(
                    step,
                    seen,
                    "loss",
                    round(row["means"][0], 5),
                    round(elapsed, 2),
                    "s",
                    peak >> 20,
                    "MiB",
                    flush=True,
                )
                info.append(row)
                records.clear()
        assert seen == epoch * len(table)
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    assert step == pre["steps"] and all(torch.isfinite(p).all() for p in parameters)
    name = mode + ".safetensors"
    signature = freeze(s.W / name, net)
    output = probe(net, basis, reference, mode)
    # Recreate both the body and the new parameters before comparing the actual routes.
    check = k.base()
    load, _ = k.model(check)
    load.install(k.cv.answer.load(s.W / name, signature))
    restored = probe(load, basis, reference, mode)
    assert torch.equal(output, restored) and torch.isfinite(restored).all()
    assert torch.cuda.max_memory_allocated() < 23.5 * (1 << 30)
    return dict(
        parameters=count,
        order=stream.hexdigest(),
        exposures=seen,
        seconds=seconds,
        steps=step,
        rate=seen / seconds,
        logs=info,
        files={name: signature},
        forecast_weight=0.25 if mode == "predict" else 0.0,
        restored=c.digest(restored.numpy().tobytes()),
        initial=pre["initial"],
        basis=pre["basis"],
        size=(s.W / name).stat().st_size,
    )


def main(pin, mode):
    assert mode in s.NAMES
    t, b = s.begin(mode, s.path("preflight"), s.R / "fit.py", *k.SOURCES, gpu=True)
    pre = s.read("preflight", pin)
    meta = s.read("lessons", pre["lessons"])
    initial = o.s.energy()
    report = run(meta, pre, mode)
    board = k.limit(o.s.measure(initial))
    s.publish(mode, t, b, board=board, preflight=pin, **report)


if __name__ == "__main__":
    main(*sys.argv[1:])
