"""The paired optical-list and noise contrastive objectives."""

from hashlib import sha256
from math import cos, pi
from time import perf_counter
import numpy as np
import torch
import torch.nn.functional as F
from equisymbol.document_eye import runtime, neighbors as n
from research.document_eye import package
from . import study as h, population
from .study import z

PASSES = 6
SITES = 16384
NEGATIVES = 64
RATE = 0.0015
STATE = "neighbors.safetensors"
COLUMNS = (
    "loss",
    "noise",
    "within",
    "sites",
    "labels",
    "in_list",
    "correct_before",
    "correct_after",
    "norm",
)


def dependencies():
    return [
        h.path("reservation"),
        h.R / "population.py",
        h.R / "learning.py",
        z.R / "streams.py",
        z.R / "atlas.py",
        *package.contract(),
    ]


def schedule(sizes):
    rng = np.random.default_rng(h.SEED)
    assert (sizes > 0).all() and (sizes <= SITES).all()
    result = []
    # One shuffled pass. Bins differ in maximum length by 128.
    upper = ((sizes + 127) // 128) * 128
    for epoch in range(PASSES):
        bins = {}
        for i in rng.permutation(len(sizes)).tolist():
            k = int(upper[i])
            batch = bins.setdefault(k, [])
            batch.append(i)
            if len(batch) == SITES // k:
                result.append((epoch, batch))
                bins[k] = []
        for batch in bins.values():
            if batch:
                result.append((epoch, batch))
    return result


def rate(step, count):
    warm = max(1, round(count * 0.05))
    if step <= warm:
        return RATE * step / warm
    return RATE * (0.05 + 0.475 * (1 + cos(pi * (step - warm) / (count - warm))))


def fingerprint(model):
    h0 = sha256()
    for k, v in sorted(model.state_dict().items()):
        h0.update(k.encode())
        h0.update(v.detach().cpu().numpy().tobytes())
    return h0.hexdigest()


def objectives(model, directions, marks, live, target, draws, amp=False):
    """Each negative is a separate occurrence, including true-direction collisions."""
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        raw, contexts, table = model(marks, live, directions)
        other = contexts @ table.index_select(0, draws).T
    meaningful = live & (target >= 0)
    positive = (contexts * n.gather(table, target)).sum(-1)
    logits = torch.cat((positive[..., None], other.float()), -1)
    sample = logits.logsumexp(-1) - positive
    noise = (sample * meaningful).sum() / meaningful.sum().clamp_min(1)
    ids = marks[..., : n.K].long()
    matches = ids == target[..., None]
    present = meaningful & matches.any(-1)
    # Camera choices are distinct. Conditioning scores are normalized over all five.
    list_logits = n.combine(marks[..., n.K : 2 * n.K], raw, ids)
    values = F.cross_entropy(
        list_logits.flatten(0, 1),
        torch.where(
            present, matches.long().argmax(-1), list_logits.argmax(-1)
        ).flatten(),
        reduction="none",
    )
    within = values.dot(present.flatten().float()) / present.sum().clamp_min(1)
    before = (meaningful & matches[..., 0]).sum()
    pred = ids.gather(-1, list_logits.argmax(-1, keepdim=True)).squeeze(-1)
    after = (meaningful & (target == pred)).sum()
    total = noise + within
    facts = torch.stack(
        (
            total,
            noise,
            within,
            live.sum(),
            meaningful.sum(),
            present.sum(),
            before,
            after,
        )
    )
    return total, facts.detach()


class Run:
    def __init__(self, reservation_pin):
        self.data = d = h.read("reservation", reservation_pin)
        assert d["qualified"]
        self.train = population.Training(d["streams"])
        counts = np.load(h.file(d, h.HIST), allow_pickle=False)
        numbers, scope = self.train.inspect()
        assert np.array_equal(numbers, counts) and scope == d["population"]
        self.schedule = schedule(self.train.sizes)
        self.counts = counts.cumsum()
        self.rng = np.random.default_rng(h.SEED + 1)
        self.pack = z.read("package", d["package"])
        self.eye = runtime.Reader.load(
            folder=z.W, pin=self.pack["files"][runtime.NAME], device="cuda"
        )
        self.prior = self.eye.model.prior.directions
        assert self.prior.shape == (len(counts), 768) and not self.prior.requires_grad
        torch.manual_seed(h.SEED)
        self.model = n.Context().cuda()
        self.initial = fingerprint(self.model)
        self.optim = torch.optim.AdamW(
            self.model.parameters(), lr=RATE, weight_decay=0.01, fused=True
        )
        self.step = 0

    def sample(self, indices):
        # Uniform integers followed by a binary search sample the actual occurrences.
        draws = self.rng.integers(0, self.counts[-1], NEGATIVES, dtype=np.int64)
        pick = np.searchsorted(self.counts, draws, side="right")
        x = self.train.batch(indices)
        assert x[0].shape[0] * x[0].shape[1] <= SITES
        return tuple(torch.as_tensor(v, device="cuda") for v in (*x, pick))

    def update(self, indices):
        self.step += 1
        self.optim.param_groups[0]["lr"] = rate(self.step, len(self.schedule))
        self.optim.zero_grad(set_to_none=True)
        loss, data = objectives(self.model, self.prior, *self.sample(indices), amp=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optim.step()
        return torch.cat((data, norm.detach().view(1)))


def now():
    torch.cuda.synchronize()
    return perf_counter()
