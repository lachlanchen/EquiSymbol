"""Paired training by streaming shared *lower* activations, one depicted turn at a time.

No frozen activation bank is retained between updates. End the differentiable
suffix at the original final normalization and score with the untied LM head.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter
from zipfile import ZipFile
import math

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from equisymbol import reading_recipes
from equisymbol.document_eye import companion, mark_transfer as m
from equisymbol.language import open_model
from equisymbol.visual_dialogue import network as n, prompt
from research.visual_dialogue import learn
from . import study as h, turns, views
from .study import c

SIZE = 16
PEAK = 0.000075
VECTOR_PEAK = 0.01
ARMS = ("image", "field")


def now():
    torch.cuda.synchronize()
    return perf_counter()


def dependencies():
    return [
        h.R / "learn.py",
        h.R / "turns.py",
        h.R / "views.py",
        h.path("views"),
        h.path("lessons"),
        h.path("reservation"),
        "research/visual_dialogue/learn.py",
        "equisymbol/coupled.py",
        "equisymbol/sightline.py",
    ]


@contextmanager
def opened():
    if torch.cuda.is_initialized():
        raise RuntimeError("GPU must be idle at entry")
    with open_model() as root, reading_recipes.writer(
        root._writers.app, "ink"
    ) as writer:
        net = writer.net
        assert writer.about["adapter_sha256"] == h.WRITER
        assert not net.training and all(not p.requires_grad for p in net.parameters())
        assert net.dtype == torch.bfloat16
        assert net.lm_head.weight.shape == (151936, m.WIDTH)
        assert n.cut_index(net.model, m.BLOCKS) == 30
        assert all(
            not p.requires_grad for p in root._writers.app._gate.delta.parameters()
        )
        assert not torch.is_inference_mode_enabled()
        yield writer
        assert not any(p.requires_grad or p.grad is not None for p in net.parameters())


class Course:
    def __init__(self, pin):
        self.release = h.read("views", pin)
        self.source = h.read("lessons", self.release["lessons"])
        self.turns = list(h.rows(self.source, turns.TURNS))
        self.layout = list(h.rows(self.release, views.LOG))
        self.album = h.file(self.release, views.VIEWS)
        assert (
            self.source["qualified"]
            and len(self.turns) == len(self.layout) == self.release["views"]
        )
        self.n = len(self.turns)
        self.steps = math.ceil(self.n / SIZE)
        sizes = []
        for i, (a, r) in enumerate(zip(self.turns, self.layout, strict=True)):
            assert a["row"] == r["row"] and a["index"] == r["index"] == i
            assert (
                len(a["y"]) == r["decision_count"] <= m.LIMIT
                and a["y"][-1] == prompt.END
            )
            sizes.append(r["n_visual_positions"] + r["decision_count"])
        self.longest = sizes.index(max(sizes))
        self.longest_answer = max(range(self.n), key=lambda j: len(self.turns[j]["y"]))
        self.order = c.digest("".join(r["row"] for r in self.turns))
        assert self.order == self.source["order"]
        self.labels = sum(len(r["y"]) for r in self.turns)

    def part(self, step):
        assert 1 <= step <= self.steps
        return range((step - 1) * SIZE, min(step * SIZE, self.n))

    @contextmanager
    def open(self):
        with ZipFile(self.album) as album:
            assert len(album.namelist()) == self.n
            yield album

    def compile(self, writer, album, i):
        row = self.turns[i]
        shot = self.layout[i]
        paper = views.open_view(album, shot)
        q = views.question(row)
        assert views.pages.identity(q) == shot["question"]
        x, g = companion.compile_images(writer.proc, paper, q, m.BUDGET)
        assert g == [shot["field"]["shape"], shot["grid_question"]]
        active = torch.as_tensor(views.signals(shot).copy())
        return x, row["y"], active


@dataclass(frozen=True)
class Boundary:
    x: torch.Tensor
    positions: torch.Tensor
    weights: torch.Tensor
    first: int
    y: torch.Tensor

    @property
    def span(self):
        return slice(self.first, self.first + len(self.y))


def freeze(net, case, *, examine=False):
    request, answer, signal = case
    device = net.lm_head.weight.device
    inputs, nq, _ = prompt.batch(
        net.model, [request], completion=[answer], device=device
    )
    first = nq[0] - 1
    assert first + len(answer) == inputs["input_ids"].shape[1]
    centres = m.align(request, signal.numpy(), first + len(answer))
    weights = torch.as_tensor(centres[None], device=device)
    assert answer[-1] == prompt.END and all(0 <= a < prompt.PAD for a in answer[:-1])
    labels = torch.tensor([*answer[:-1], prompt.PAD + 1], device=device)
    x = n.encode(net.model, inputs, blocks=m.BLOCKS)
    assert not x.requires_grad and x.dtype == net.lm_head.weight.dtype
    body = Boundary(x, inputs["position_ids"], weights, first, labels)
    return (body, inputs) if examine else body


def complete(trunk, states, pos, recompute):
    if not recompute:
        return n.complete(trunk, states, pos, blocks=m.BLOCKS)
    lm = trunk.language_model
    cut = n.cut_index(trunk, m.BLOCKS)
    clock = torch.arange(states.shape[1], device=states.device)
    rotary = lm.rotary_emb(states, pos[1:])
    for layer in lm.layers[cut:]:
        states = checkpoint(
            layer,
            states,
            position_embeddings=rotary,
            position_ids=pos[0],
            attention_mask=None,
            use_cache=False,
            cache_position=clock,
            use_reentrant=False,
            preserve_rng_state=False,
        )
    return lm.norm(states)


def likelihood(head, states, gold):
    """Compress internal roles out of the legal panel. The two natural stops remain."""
    z = learn.panel_logits(head(states)).float()
    loss = F.cross_entropy(z, gold, reduction="mean")
    hits = (z.detach().argmax(1) == gold).sum()
    return loss, hits


def fraction(i, steps):
    assert 1 <= i <= steps
    warm = math.ceil(steps / 20)
    if i <= warm:
        return i / warm
    return 0.55 + 0.45 * math.cos(math.pi * (i - warm) / (steps - warm))


def fresh(trunk, device):
    systems = {}
    for key in ARMS:
        torch.manual_seed(m.SEED)
        delta = m.Change(trunk, key).to(device)
        spec = [dict(params=list(delta.branch.parameters()), lr=PEAK)]
        if key == "field":
            spec.append(dict(params=[delta.vector], lr=VECTOR_PEAK))
        opt = torch.optim.AdamW(
            spec, betas=(0.9, 0.95), weight_decay=0.01, fused=device.type == "cuda"
        )
        systems[key] = (delta, opt)
    assert learn.digest(systems["image"][0].branch.state_dict()) == learn.digest(
        systems["field"][0].branch.state_dict()
    )
    p = set(map(id, systems["image"][0].parameters()))
    assert not p.intersection(map(id, systems["field"][0].parameters()))
    return systems


def status(systems):
    return {
        key: dict(
            digest=learn.digest(model.state_dict()),
            parameters=sum(p.numel() for p in model.parameters()),
        )
        for key, (model, _) in systems.items()
    }


def accumulate(net, delta, view, ncases, recompute):
    with delta.branch.apply_to(net.model):
        x = delta.modify(view.x, view.weights)
        upper = complete(net.model, x, view.positions, recompute)
        losses, hits = likelihood(net.lm_head, upper[0, view.span], view.y)
        (losses / ncases).backward()
    return torch.stack(
        [
            losses.detach().double(),
            losses.detach().double() * len(view.y),
            hits.double(),
        ]
    )


def train_step(writer, systems, course, album, step, *, recompute):
    device = writer.net.lm_head.weight.device
    indices = course.part(step)
    nturns = len(indices)
    factor = fraction(step, course.steps)
    total = {key: torch.zeros(3, dtype=torch.float64, device=device) for key in ARMS}
    for _, opt in systems.values():
        opt.zero_grad(set_to_none=True)
        for group, rate in zip(opt.param_groups, (PEAK, VECTOR_PEAK)):
            group["lr"] = factor * rate
    labels = places = 0
    for i in indices:
        data = freeze(writer.net, course.compile(writer, album, i))
        labels += len(data.y)
        places += data.x.size(1)
        for key in ARMS:
            total[key] += accumulate(
                writer.net, systems[key][0], data, nturns, recompute
            )
        del data
    log = dict(
        step=step,
        first=indices.start,
        stop=indices.stop,
        turns=nturns,
        labels=labels,
        positions=places,
        lr=PEAK * factor,
        vector_lr=VECTOR_PEAK * factor,
    )
    for key, (change, opt) in systems.items():
        assert all(p.grad is not None for p in change.parameters())
        norm = torch.nn.utils.clip_grad_norm_(
            change.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        ce, nats, correct = total[key].tolist()
        measured = dict(
            ce=ce / nturns, nats=nats, correct=int(correct), norm=float(norm)
        )
        if key == "field":
            measured["rms"] = float(change.vector.detach().square().mean().sqrt())
        assert all(math.isfinite(x) for x in measured.values())
        log[key] = measured
    return log
