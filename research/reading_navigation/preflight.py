"""Check the exact probability calculation and a complete real optimizer step."""

import sys
import numpy as np
import torch
from . import course as k, study as s, fixture
from .study import c, o


def main(pin):
    t, b = s.begin(
        "preflight",
        s.path("lessons"),
        s.R / "preflight.py",
        s.R / "fixture.py",
        *k.SOURCES,
        gpu=True,
    )
    meta = s.read("lessons", pin)
    comps = {v: fixture.check(a) for v, a in zip(s.NAMES, (0.0, 0.25))}
    start = o.s.energy()
    room = k.base()
    basis = k.state(meta, room)
    source = room.reader.language
    net, count = k.model(room)
    assert source is net.language
    checkpoint = k.old.weight_hash(net)
    table = k.table(meta, "lessons", True)
    assert len(table) == meta["rows"]
    lengths = np.count_nonzero(table["q"], axis=1) + np.count_nonzero(
        table["x"], axis=2
    ).max(1)
    plan = k.sets(table, 1)
    examples = np.argsort(-lengths, kind="stable")[: k.BATCH]
    train = k.assemble(table, examples, room.device)
    from equisymbol.reading_on import model

    with torch.no_grad():
        inputs = (basis, *train[1:4])
        old_z, old_scores = model.features(source, *inputs)[2:4]
        new_z, new_scores = net.encode(*inputs)
        equal = torch.equal(old_z, new_z) and torch.equal(old_scores, new_scores)
        assert equal
        del old_z, old_scores, new_z, new_scores
    opt = k.adam(net)
    cost, terms, windows, inside = k.score(
        net, basis, basis[1:].mean(0), train, "predict"
    )
    shape = windows.exp().sum(-1)
    error = max(
        (shape - 1).abs().max().item(),
        (inside.exp().sum((-1, -2)) - 1).abs().max().item(),
    )
    assert error < 5e-5 and torch.isfinite(cost) and torch.isfinite(terms).all()
    cost.backward()
    parameters = list(net.adapted().values())
    for name, p in net.adapted().items():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert all(
        any(torch.count_nonzero(p.grad) for p in layer.parameters())
        for layer in source.reader.body[k.nav.DEPTH :]
    )
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
    opt.step()
    assert torch.isfinite(norm) and k.old.weight_hash(net) != checkpoint
    assert all(
        p.grad is None
        for v in source.reader.body[: k.nav.DEPTH]
        for p in v.parameters()
    )
    board = k.limit(o.s.measure(start))
    probe = dict(
        loss=cost.item(), norm=norm.item(), error=error, shape=list(train[1].shape)
    )
    print(count, probe, board["allocated"], flush=True)
    s.publish(
        "preflight",
        t,
        b,
        lessons=pin,
        checks=comps,
        parameters=count,
        identical_before_adaptation=equal,
        pretrain=k.PRE,
        board=board,
        probe=probe,
        initial=checkpoint,
        basis=c.digest(basis.cpu().numpy().tobytes()),
        steps=k.EPOCHS * len(plan),
        largest=int(lengths.max()),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
