"""Real training images through both directions of the lane kernel before fitting."""

import sys
import torch
import numpy as np
from torch.nn import functional as F
from . import study as o, course as k, kernel
from .study import c, s
from equisymbol.reading_on import canvas as cv, filter as filt, model as m


def agree(batch, net, room):
    """Supply identical predictions, condition on the whole actual ink history."""
    x, n, q, y, mask = batch
    net.eval()
    with torch.no_grad():
        enc = m.features(room.reader.language, room.basis, x, n, q)
        prior = F.pad(y[:, :-1], (1, 0))
        g, p, a = net.scores(room.basis, prior, x, net.prepare(enc))
        law, jump, gate = filt.proposal(g, p, a, net.enabled)
        fresh = law.gather(-1, y[..., None]).squeeze(-1)
        before = net(room.basis, x, y, enc)
        norm = float((law.sum(-1) + jump.sum(-1) - 1).abs().max())
        assert norm < 2e-5
        stream = net.generate(room.basis, x, enc, limit=4)
        first = float((stream[:, 0, 3] - before[:, 0].exp()).min())
        assert first > -1e-5
        del law, g, p, a
    ups = torch.randn_like(fresh) * mask
    raw = (jump, fresh, gate)
    expected = [x.double().requires_grad_(True) for x in raw]
    actual = [x.requires_grad_(True) for x in raw]
    ref = filt.observed(x, y, *expected)
    pred = filt.likelihood(x, y, *actual)
    dx = torch.autograd.grad(ref, expected, grad_outputs=ups.double())
    dy = torch.autograd.grad(pred, actual, grad_outputs=ups)
    diff = {}
    for name, lhs, r in zip(
        ("joint", "model", "jump", "drawn", "gate"),
        (pred, before, *dy),
        (ref, ref, *dx),
        strict=True,
    ):
        delta = float(
            ((lhs.detach().double() - r.detach()).abs() / (1 + r.detach().abs())).max()
        )
        assert delta < 5e-4, (name, delta)
        diff[name] = delta
    return dict(
        shape=[*jump.shape],
        decisions=int(mask.sum()),
        comparisons=sum(t.numel() for t in dx) + pred.numel() * 2,
        errors=diff,
        normalization=norm,
        greedy_gap=first,
    )


def check_train(lessons, net, room):
    """Largest shapes in the actual course by source and target lengths. No update."""
    groups = lessons.plan()[0]

    def dense(ix):
        return int(lessons.rows[ix, 3].max()) + int(lessons.rows[ix, 1:3].sum(-1).max())

    ix = max(groups, key=dense)
    x, n, q, y, mask = lessons.batch(ix, room.device)
    net.train()
    net.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        enc = m.features(room.reader.language, room.basis, x, n, q)
        ll = net(room.basis, x, y, enc)
        loss = (-(ll * mask).sum() if ll.ndim == 2 else -ll.sum()) / mask.sum()
    loss.backward()
    params = list(net.parameters())
    assert all(p.grad is not None for p in params)
    assert not any(p.grad is not None for p in room.reader.parameters())
    value = float(
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0, error_if_nonfinite=True)
    )
    assert value > 0
    net.zero_grad(set_to_none=True)
    return dict(
        batch=len(ix),
        width=x.shape[1],
        steps=y.shape[1],
        loss=loss.item(),
        grad_norm=value,
        tensors=len(params),
        peak=torch.cuda.max_memory_allocated(),
    )


def main(data):
    t, pins = o.begin(
        "preflight",
        o.R / "preflight.py",
        o.R / "fit.py",
        o.R / "kernel.py",
        *k.SOURCES,
        gpu=True,
    )
    torch.set_float32_matmul_precision("highest")
    start = s.energy()
    original = kernel.compare("cuda")
    print("random checks", original, flush=True)
    roster = o.read("roster", data)
    reader, table, col = k.open_base(roster)
    buttons = cv.missing(table, col)
    extras = cv.features(reader, table[buttons - 1]).cpu()
    path = o.W / "additional.npy"
    room = cv.Room.make(reader, table, col, extras)
    basis = c.digest(room.basis.cpu().numpy().tobytes())
    lessons = k.Lessons.get(roster)
    row = lessons.batch(np.arange(4), room.device)
    arms = {}
    for arm in o.FITS:
        writer = lessons.create(arm, room.device)
        before = k.weight_hash(writer)
        initial = k.weight_hash(writer, True)
        check = agree(row, writer, room)
        test = check_train(lessons, writer, room)
        assert before == k.weight_hash(writer)
        print(arm, check, test, flush=True)
        arms[arm] = dict(
            initial=before,
            shared=initial,
            check=check,
            training=test,
            parameters=k.dimensions(writer, reader),
        )
        del writer
    assert len({row["shared"] for row in arms.values()}) == 1
    assert arms["jump"]["initial"] == arms["follow"]["initial"]
    files = {
        path.name: c.install(
            path, lambda f: np.save(f, extras.numpy(), allow_pickle=False)
        )
    }
    again = k.classroom(roster, dict(files=files, basis=basis))
    assert torch.equal(again.basis, room.basis)
    o.publish(
        "preflight",
        t,
        pins,
        files=files,
        roster=data,
        kernels=original,
        basis=basis,
        extra=len(buttons),
        arms=arms,
        scheduled=roster["schedule"],
        decisions=lessons.decisions,
        epoch=lessons.sizes,
        updates=0,
        board=s.measure(start),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
