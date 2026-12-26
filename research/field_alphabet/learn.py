"""Train on recovered macro actions. No loss term per character within a field."""

import math
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from equisymbol.visual_dialogue import field_alphabet as m, network
from research.inline_glyphs import learn as setup
from research.visual_dialogue import learn as base, common as c
from research.page_alphabet import learn as parent
from . import study as s


def fresh(net, mode):
    if mode not in m.MODES:
        raise ValueError("Unknown condition")
    w, op = parent.fresh(net, "page")
    root = s.earlier.read("fit-page", s.PARENT)
    path = c.check(s.earlier.weights("page"), root["weights"])
    w.load_state_dict(load_file(path), strict=True)
    assert base.digest(w.state_dict()) == root["terminal"]
    w.resolution = mode
    w.book_codes = m.Frame(w, net.lm_head)
    return w, op


def group(fd, i, turns, split, net, supervision):
    for j, positions in enumerate(split):
        x, t, v, starts, old = parent.cached(
            fd, i, j, positions, turns, net.lm_head.weight.device
        )
        wanted = [supervision[k] for k in positions]
        for a, b in zip(old, wanted, strict=True):
            assert all(a[k] == b[k] for k in ("index", "j", "rank", "count"))
        yield x, t, v, starts, wanted


def forward(net, w, batch):
    x, t, v, starts, rows = batch
    device = x.device
    counts = [r["count"] for r in rows]
    codes, fail = w.book_codes.make(v, counts, w.resolution)
    y = [r["y"] for r in rows]
    if any(len(a) > m.CAP or a[-1] != m.END or m.END in a[:-1] for a in y):
        raise ValueError("Incomplete example")
    inputs, clock = m.enter(x, t, starts, [a[:-1] for a in y], codes)
    h = network.complete(net.model, inputs, clock)
    row = torch.tensor([j for j, a in enumerate(y) for _ in a], device=device)
    idx = torch.tensor(
        [q - 1 + k for q, a in zip(starts, y, strict=True) for k in range(len(a))],
        device=device,
    )
    widths = torch.tensor([len(a) for a in y], device=device)
    want = torch.tensor([k for a in y for k in a], device=device)
    mask = torch.tensor([r["mask"] for r in rows], dtype=torch.bool, device=device)
    raw = m.logits(net.lm_head, w, h[row, idx], codes[row], mask[row])
    losses = F.cross_entropy(raw, want, reduction="none")
    answer = (losses / widths[row]).sum()
    pred = raw.detach().argmax(1)
    ok = pred.eq(want)
    fine = (want >= m.N) & (want < m.END)
    picture = want < m.N
    end = want == m.END
    stats = torch.stack(
        [
            answer.detach(),
            losses.detach().sum(),
            ok.sum(),
            picture.sum(),
            (ok & picture).sum(),
            fine.sum(),
            (ok & fine).sum(),
            end.sum(),
            (ok & end).sum(),
        ]
    ).double()
    return answer, stats, sum(fail)


def step(net, w, op, stream, number):
    lr = setup.rate(number, 768)
    op.param_groups[0]["lr"] = lr
    op.param_groups[1]["lr"] = 2 * lr
    op.zero_grad(set_to_none=True)
    count = 0
    bad = 0
    total = 0
    with w.update.apply_to(net.model):
        for batch in stream:
            loss, stat, fail = forward(net, w, batch)
            (loss / setup.BATCH).backward()
            count += len(batch[-1])
            total = total + stat
            bad += fail
            del batch, loss, stat
    if count != 16 or any(a.grad is None for a in w.parameters()):
        raise ValueError("Incomplete training update")
    norm = torch.nn.utils.clip_grad_norm_(w.parameters(), 1.0, error_if_nonfinite=True)
    grad = (
        base.digest({k: a.grad for k, a in w.named_parameters()})
        if number == 1
        else None
    )
    op.step()
    a, b, good, p, pr, f, fr, e, er = total.tolist()
    assert all(map(math.isfinite, (a, b))) and e == 16
    return dict(
        step=number,
        lr=lr,
        loss=a / count,
        nll=b,
        correct=int(good),
        picture=int(p),
        picture_right=int(pr),
        fine=int(f),
        fine_right=int(fr),
        stops=int(e),
        stops_right=int(er),
        fallback=bad,
        grad_norm=float(norm),
        gradient=grad,
    )
