"""Restoring, teaching and hashing the local table around an immutable reading model."""

from hashlib import sha256
from safetensors.torch import load_file
import numpy as np
import torch
from torch.nn import functional as F

from equisymbol.answer_runs.tape import rotary
from equisymbol.phrase_ink import restore, write
from equisymbol.open_quote.model import Registers, Attached, prototypes
from research.answer_runs import study as old
from research.phrase_ink import learn
from research.following_ink import batches
from . import course, study as s

RATES = (0.0005, 0.01)
FILES = [
    *course.BIND,
    s.R / "training.py",
    s.A / "training.md",
    "equisymbol/phrase_ink/write.py",
    "equisymbol/following_ink/model.py",
    "research/following_ink/batches.py",
    "tests/test_open_fit.py",
]


def digest(params):
    q = sha256()
    for name, v in sorted(params.items()):
        q.update(name.encode())
        q.update(str((v.dtype, tuple(v.shape))).encode())
        for piece in v.detach().contiguous().view(-1).split(1 << 22):
            q.update(piece.view(torch.uint8).cpu().numpy())
    return q.hexdigest()


def frozen(body):
    if any(p.requires_grad for p in body.parameters()):
        raise ValueError("Trainable language body")
    return digest(body.state_dict())


def attach(tape, pin=course.FIT):
    if pin != course.FIT:
        raise ValueError("Unknown language fit")
    doc = old.read("fit", pin)
    assert doc["base"] == restore.WEIGHTS and doc["bank"] == old.IDENTITY["bank"]
    net = rotary(restore.restore(tape.abc, seed=old.SEED)).eval()
    net.load_delta(load_file(str(old.file(doc, learn.WEIGHTS))))
    assert learn.signature(net) == doc["terminal"] and doc["params"] == net.count()
    net.requires_grad_(False)
    net.enable(True)
    return net


def create(net, tape, arm):
    rows = prototypes(net, tape)
    table = Registers(rows, arm).to(rows.device)
    if arm == "free":
        shared = Registers(rows, "frozen").to(rows.device)
        with torch.no_grad():
            a, b, v = shared()
            table.rows.copy_(torch.stack((a, b)))
            table.bias.copy_(v)
    return table


def frames(table):
    return digest(dict(zip(("input", "output", "bias"), table(), strict=True)))


def optimizer(table):
    vectors, scalars = [], []
    for n, x in table.named_parameters():
        if not x.requires_grad:
            raise ValueError("Not a learned register")
        (scalars if n in ("radius", "bias") else vectors).append(x)
    return torch.optim.AdamW(
        [
            dict(params=g, lr=v, peak=v)
            for g, v in zip((vectors, scalars), RATES, strict=True)
        ],
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.0,
        foreach=False,
    )


def batch(data, group, device):
    ids, pos, y = learn.pack(data, *group, device=device)
    active = torch.from_numpy(group[0][:, 5].astype(np.int64)).to(device)
    return ids, pos, y, active


def step(net, table, inputs, opt, value):
    ids, pos, y, active = inputs
    opt.zero_grad(set_to_none=True)
    for g in opt.param_groups:
        g["lr"] = g["peak"] * value
    scores = Attached(net, table).teach(ids, pos, active)
    loss = F.cross_entropy(scores, y)
    loss.backward()
    n = torch.nn.utils.clip_grad_norm_(table.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    with torch.no_grad():
        top = scores.argmax(-1) == y
        new = y >= net.shape.choices
        return torch.stack(
            (
                loss.detach(),
                n,
                top.sum(),
                y.new_tensor(y.numel()),
                new.sum(),
                (top & new).sum(),
            )
        ).float()


def summarize(history):
    a = torch.stack(history).double().cpu().numpy()
    assert np.isfinite(a).all()
    return dict(
        steps=len(a),
        targets=int(a[:, 3].sum()),
        local=int(a[:, 4].sum()),
        mean_nats=float(a[:, 0] @ a[:, 3] / a[:, 3].sum()),
        hits=int(a[:, 2].sum()),
        local_hits=int(a[:, 5].sum()),
        max_grad=float(a[:, 1].max()),
    )


@torch.no_grad()
def compare(net, table, ix, data):
    """Incremental and full histories at real named and local targets."""
    active = Attached(net, table)
    offset = net.shape.choices
    chosen = []
    for row in ix:
        _, start, n, a, *_ = row.tolist()
        target = data[start + n : start + n + a - 1]
        ids = np.flatnonzero(target >= offset)
        if len(ids) and n + int(ids[0]) + course.MAX_MARKS <= net.shape.max_steps:
            chosen.append((int(row[0]), start, n, int(ids[0]), int(target[ids[0]])))
    assert chosen
    chosen.sort(key=lambda v: v[2])
    details = []
    for i in [0, len(chosen) // 2, len(chosen) - 1]:
        key, off, n, j, target = chosen[i]
        prefix = tuple(data[off : off + n + j].tolist())
        remaining = prefix + (target,)
        first, cache = write.begin(active, [prefix])
        next_one, _ = write.after(active, cache, [target])
        both = active.head(
            active.hidden(torch.tensor([remaining], device=net.output.device))[0][
                0, -2:
            ]
        )
        full_cache = torch.cat((first, next_one))
        diff = float((both - full_cache).abs().max())
        assert np.isfinite(diff)
        expected = int(data[off + n + j + 1])
        at = torch.tensor([target, expected], device=net.output.device)

        def judge(w):
            return F.cross_entropy(w, at, reduction="none").tolist()

        details.append(
            dict(
                key=key,
                prefix=n + j,
                abs_logit=diff,
                full=judge(both),
                cached=judge(full_cache),
                agree=(both.argmax(-1) == full_cache.argmax(-1)).tolist(),
            )
        )
    return details


def schedule(ix, cap):
    order, plan = batches.schedule(ix, cap)
    assert len(order) == len(ix)
    return order, plan


def take(ix, order, plan):
    return batches.values(ix, order, plan)
