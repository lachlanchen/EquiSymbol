"""One fixed course over authentic photographs. No page or answer labels as input."""

from hashlib import sha256
from time import perf_counter
import numpy as np
import torch

from equisymbol.document_eye import full_vision as v
from . import study as h, batches as a

LOG = (
    "step",
    "rate",
    "loss",
    "classification",
    "prediction",
    "correct",
    "supervised",
    "hidden",
    "sites",
    "aligned",
    "norm",
)
TEMPERATURES = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5]


def now():
    torch.cuda.synchronize()
    return perf_counter()


def fingerprint(model):
    d = sha256()
    for k, t in sorted(model.state_dict().items()):
        d.update(k.encode())
        d.update(t.detach().contiguous().cpu().numpy().tobytes())
    return d.hexdigest()


def count(model):
    total = sum(p.numel() for p in model.parameters())
    # The supervision-only head, with no use at inference.
    return dict(
        all=total,
        serving=total - sum(p.numel() for p in model.target.parameters()),
        bank=model.bank.numel(),
        regenerated=model.kind == "code",
    )


def initialize(arm, reference):
    if arm not in h.ARMS:
        raise ValueError("Invalid arm")
    torch.manual_seed(h.SEED)
    model = v.Reader(arm, reference).cuda()
    initial = fingerprint(model)
    optim = torch.optim.AdamW(
        model.parameters(),
        lr=a.RATE,
        weight_decay=0.01,
        betas=(0.9, 0.999),
        eps=1e-8,
        fused=True,
    )
    return model, initial, optim


class Course:
    def __init__(self, pin):
        self.data = h.record("collect", pin)
        assert self.data["qualified"]
        self.reserved = h.record("reservation", self.data["reservation"])
        self.reader = a.reader(self.reserved)
        self.base = self.reader.camera.fovea
        self.reference = self.base.bank
        self.pages, fit, cal = a.open_bank(self.data)
        self.calibration = torch.as_tensor(cal, device="cuda")
        self.order = a.plan(fit)
        self.digest = h.c.digest(self.order.tobytes())
        self.indices = torch.as_tensor(self.order, device="cuda")
        self.limit = (len(fit) + a.COUNT - 1) // a.COUNT
        self.steps = len(self.order) * self.limit
        self.index = None

    def batch(self, indices):
        return a.unpack(self.pages.index_select(0, indices))

    def first(self):
        return self.batch(self.indices[0, : a.COUNT])


class Fit:
    def __init__(self, course, arm):
        self.course = course
        self.model, self.initial, self.opt = initialize(arm, course.reference)
        self.seed = torch.Generator(device="cuda").manual_seed(h.SEED + 1)
        self.step = 0
        self.masks = []

    def update(self, batch, **kwargs):
        live = batch[2]
        self.step += 1
        lr = a.rate(self.step, self.course.steps)
        for g in self.opt.param_groups:
            g["lr"] = lr
        self.opt.zero_grad(set_to_none=True)
        mask = torch.rand(live.shape, generator=self.seed, device=live.device) < 0.125
        loss, row = a.spectral(self.model, batch, mask, **kwargs)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.opt.step()
        return torch.cat(
            (torch.as_tensor([self.step, lr], device=live.device), row, norm[None])
        ).detach(), mask


@torch.inference_mode()
def calibrate(model, run):
    # No choice of weights during calibration.
    model.eval()
    total = torch.zeros(len(TEMPERATURES), device="cuda", dtype=torch.float64)
    n = hits = sites = 0
    for idx in run.calibration.split(a.COUNT):
        x, y, valid = run.batch(idx)
        query, _ = model(x, valid)
        selected = valid & (y >= 0)
        scores = model.logits(query[selected])
        lab = y[selected]
        hits += int((scores.argmax(1) == lab).sum().item())
        n += len(lab)
        sites += int(valid.sum().item())
        for i, temp in enumerate(TEMPERATURES):
            total[i] += (
                torch.nn.functional.cross_entropy(scores / temp, lab, reduction="none")
                .double()
                .sum()
            )
    course = run.data["course"]["calibration"]
    assert n == course["labels"] > 0 and sites == course["sites"]
    bpc = total.cpu().numpy() / n / np.log(2.0)
    assert np.isfinite(bpc).all()
    return dict(
        labels=n,
        sites=sites,
        top1=hits,
        temperatures=TEMPERATURES,
        bits=bpc.tolist(),
        chosen=TEMPERATURES[int(bpc.argmin())],
    )
