"""Both updates start with the same visual PERT reader and field."""

import numpy as np
from safetensors.torch import load_file
import torch
from torch import nn
from equisymbol.document_eye import reader as m, connected as n
from research.document_eye import learner as u
from . import study as s
from .study import z, c

METRICS = (
    "total",
    "membership",
    "positive",
    "overlap",
    "path",
    "documents",
    "locations",
    "masked",
    "positives",
    "norm",
)


def filename(kind):
    return kind + ".safetensors"


def loss(out, answer, live, table):
    bce, positive, error = u.cost(out.logits, out.direction, answer, live, table)
    nll = n.surprise(out.logits, out.r, answer, live).mean()
    return bce + u.FIELD * (positive + error) + nll, (bce, positive, error, nll)


def restored(receipt, device="cuda"):
    kind = receipt["stage"]
    assert kind in s.ARMS
    obj = n.Reader(m.PageReader(u.context.Reader(u.a.SIZE, 11)), kind == "coupled")
    obj.load_state_dict(load_file(s.file(receipt, filename(kind))))
    assert u.digest(obj) == receipt["final"]
    return obj.to(device).eval().requires_grad_(False)


def example(reader, sample):
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        a = reader.eval()(sample.data)
    assert all(torch.isfinite(x).all() for x in a)
    return [x.cpu() for x in a]


class Session:
    def __init__(self, kind, config):
        if kind not in s.ARMS:
            raise ValueError("Unknown fit")
        torch.manual_seed(z.SEED)
        self.model = n.Reader(m.PageReader(u.inherited()), kind == "coupled")
        self.initial = u.digest(self.model.body)
        self.start = u.digest(self.model)
        assert self.initial == config["initial"]
        self.model.cuda().train()
        self.masker = torch.Generator(device="cuda").manual_seed(z.SEED + 1)
        first = list(self.model.body.prior.parameters())
        second = list(self.model.body.field.parameters())
        if self.model.coupled:
            second += list(self.model.edge.parameters())
        self.parameters = first + second
        assert len({id(p) for p in self.parameters}) == len(self.parameters)
        assert {id(p) for p in self.model.parameters() if p.requires_grad} == {
            id(p) for p in self.parameters
        }
        self.table = u.features("cuda")
        self.opt = torch.optim.AdamW(
            [
                dict(params=params, lr=lr)
                for params, lr in zip((first, second), u.RATE, strict=True)
            ],
            weight_decay=0.01,
            fused=True,
        )
        self.counts = dict(
            trainable=sum(p.numel() for p in self.parameters),
            stored=sum(p.numel() for p in self.model.parameters()),
            buffers=sum(p.numel() for p in self.model.buffers()),
            edge=sum(p.numel() for p in self.model.edge.parameters()),
        )

    def step(self, sample, k, total):
        self.opt.zero_grad(set_to_none=True)
        for g, rate in zip(self.opt.param_groups, u.RATE, strict=True):
            g["lr"] = rate * u.gradient_rate(k, total)
        hidden = u.occlude(sample.data, self.masker)
        live = sample.data.active()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.model(sample.data, hidden)
            value, measures = loss(out, sample.answer, live, self.table)
        value.backward()
        norm = nn.utils.clip_grad_norm_(self.parameters, 1.0)
        self.opt.step()
        return torch.stack(
            [
                value,
                *measures,
                value.new_tensor(len(live)),
                live.sum(),
                hidden.sum(),
                sample.answer.sum(),
                norm,
            ]
        ).detach(), hidden


def metrics(pack):
    data = torch.stack(pack).double().cpu().numpy()
    if not np.isfinite(data).all():
        raise FloatingPointError("Invalid update")
    return dict(
        mean=dict(zip(METRICS, data.mean(0).tolist(), strict=True)),
        max_norm=float(data[:, -1].max()),
    )


def mask_digest(run):
    return c.digest(run.masker.get_state().cpu().numpy().tobytes())
