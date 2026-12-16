"""Original batches, one teacher, one bridged page and one recurrent decoder."""

from hashlib import sha256
from math import ceil, pi, cos

import torch
from safetensors.torch import load_file
from equisymbol import folded_writing as pen
from research.context_writing import reserve, engine as context
from research.glyph_law.student import engine as student
from research.glyph_context import train as learned
from research.stream_legend import sha, read
from . import news

PUBLIC, LOCAL = news.PUBLIC, news.LOCAL
PROTOCOL = "951609e9e04140ed7f5eb7cdbb3e46c4e44eb7b53aed3f32036cac0c5f3d4a32"
CORRECTION = "b65d50cc5964ed5173724430838e98ac6b7b21b9a5b72522d5738d9ea0ce2bca"
TRIAL = PUBLIC / "trial.json"
REPORT = PUBLIC / "fit.json"
ROOT = LOCAL / "trained"
SEED = 602981
FULL = 165707
SHORT = 60280
SPREAD = 192
ADMIT = 20700
LIMIT = 23400
TRIAL_SECONDS = 1800
PEAKS = dict(page=0.00048, decoder=0.00032, paint=0.00010)
SOURCES = (
    "equisymbol/folded_writing.py",
    "research/folded_writing/engine.py",
    "research/folded_writing/train.py",
    "research/folded_writing/news.py",
    "research/glyph_law/student/fit.py",
    "research/context_writing/reserve.py",
)


def links(panel, reader, verify):
    news.verify(panel)
    assert sha(PUBLIC / "protocol.md") == PROTOCOL and sha(PUBLIC / "inventory.md") == CORRECTION
    assert learned.TRIAL.is_file() and sha(learned.TRIAL) == verify
    release, original = learned.paths("shared")
    assert sha(release) == reader
    doc = read(release)
    assert doc["job"]["arm"] == "shared" and doc["job"]["trial"] == verify
    assert doc["step"] == doc["job"]["total"] == learned.PERIOD * read(learned.TRIAL)["traversals"]
    assert doc["history"] == sha(original / "history.json") and doc["weights"] == sha(
        original / "weights.safetensors"
    )
    parent = student.source()
    return dict(
        protocol=PROTOCOL,
        correction=CORRECTION,
        seed=SEED,
        code={**context.codes(), **{p: sha(p) for p in SOURCES}},
        reader=reader,
        reader_trial=verify,
        reader_weights=doc["weights"],
        teacher=parent,
        panel=panel,
        torch=str(torch.__version__),
        peaks=PEAKS,
        pen=pen.PEN_SIZE,
    )


def original(course):
    if course == FULL:
        return student.order()
    if course != SHORT:
        raise ValueError("Invalid number of updates")
    plan, spec = reserve.schedule()
    assert spec == reserve.approved(news.PREVIOUS)["design"]
    return plan, spec


def steps(i, total):
    if not 1 <= i <= total or total not in (FULL, SHORT):
        raise ValueError("Bad step")
    warm = ceil(0.03 * total)
    return i / warm if i <= warm else 0.54 + 0.46 * cos(pi * (i - warm) / (total - warm))


def optimizer(net):
    values = {}
    for name, p in net.named_parameters():
        kind = name.split(".", 1)[0]
        if kind in ("format", "marker"):
            kind = "decoder"
        elif kind not in PEAKS:
            kind = "decoder"
        assert p.requires_grad
        values.setdefault((kind, p.ndim >= 2), []).append(p)
    assert {k for k, _ in values} == set(PEAKS)
    return torch.optim.AdamW(
        [
            dict(params=v, kind=g, weight_decay=0.08 if decay else 0.0)
            for (g, decay), v in values.items()
        ],
        lr=1e-4,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=next(net.parameters()).is_cuda,
    )


def initial(device, meta):
    reader = learned.restore("shared", meta["reader"], meta["reader_trial"], device)
    assert reader.fit == meta["reader_weights"]
    source = student.src.LOCAL / "shared/writer.safetensors"
    assert sha(source) == meta["teacher"]["weights"] == student.small.WEIGHTS
    bank = student.src.pictures()
    teacher = pen.Writer(canvas=pen.small_pen.model.glyph_law.Shared(bank))
    teacher.load_state_dict(load_file(str(source)), strict=True)
    assert student.src.state(teacher) == meta["teacher"]["selected"]
    torch.manual_seed(SEED)
    net = pen.new(reader, bank)
    keep = pen.inherit(net, teacher)
    return (
        net.train().requires_grad_(True).to(device),
        teacher.eval().requires_grad_(False).to(device),
        reader,
        keep,
    )


@torch.no_grad()
def identical(net, b):
    """Compare the adapted page projected before any update to the original frozen function."""
    x = b.pixels[:2].float()
    roles = b.roles[:2]
    valid = roles != student.learn.pen.SOURCE_PAD
    spots = roles == student.learn.pen.CELL
    shadow = torch.arange(roles.size(1), device=roles.device)[None, :].masked_fill(spots, 0)
    field = roles.gather(1, torch.cummax(shadow, dim=1).values)
    features = (net.marker(roles) + net.format(field)).masked_fill(~valid[..., None], 0.0)
    g = student.learn.pen
    tags = torch.where(spots, g.GLYPH, torch.where(valid, g.TURN, g.PAD))
    before = net.page.request.encoder(x, tags, features=features, attend=valid)
    folded = net.encode(x, roles).visible
    assert torch.equal(before, folded) and torch.isfinite(before).all()
    return sha256(before.cpu().contiguous().numpy().tobytes()).hexdigest()


class Worker:
    def __init__(self, data, meta):
        self.net, self.teacher, self.reader, kept = initial(data.device, meta)
        self.data = data
        self.opt = optimizer(self.net)
        self.tutor = student.PartitionTutor(self.net.paint, self.teacher.paint)
        self.initial = student.src.state(self.net)
        self.kept = kept
        self.fixed = dict(
            reader=student.src.state_hash(self.reader.layer),
            teacher=student.src.state_hash(self.teacher),
        )
        assert self.fixed["teacher"] == meta["teacher"]["selected"]["state"]
        assert self.initial["parameters"] == pen.PEN_SIZE
        assert not set(self.net.parameters()).intersection(self.reader.layer.parameters())
        assert not set(self.net.parameters()).intersection(self.teacher.parameters())
        assert len(self.opt.param_groups) > 1
        self.identity = identical(self.net, student.sample(data, 0, 0)[0])

    def check(self):
        assert self.net.page.request.encoder is self.reader.layer.encoder
        for k, m in (("teacher", self.teacher), ("reader", self.reader.layer)):
            assert not m.training and not any(
                p.grad is not None or p.requires_grad for p in m.parameters()
            )
            assert student.src.state_hash(m) == self.fixed[k]
        return dict(initial=self.initial, kept=self.kept, frozen=self.fixed, identity=self.identity)

    def update(self, k):
        n = int(self.data.plan.batch[k]["active"])
        factor = steps(k + 1, len(self.data.plan.batch))
        for group in self.opt.param_groups:
            group["lr"] = factor * PEAKS[group["kind"]]
        self.opt.zero_grad(set_to_none=True)
        actual = draw = 0
        stats = 0
        for lane in (0, 1):
            b, index, truth, valid = student.sample(self.data, k, lane)
            actual += valid
            draw += len(truth)
            g = torch.Generator(device=self.data.device).manual_seed(SEED + 10000000 + 2 * k + lane)
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=torch.device(self.data.device).type == "cuda"
            ):
                loss, record = student.guided_loss(
                    self.net, self.teacher, self.tutor, b, index, truth, g
                )
            (loss * (1.0 / n)).backward()
            stats = stats + record.double()
            del loss, b, record
        assert actual == n and actual > 0
        norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0, foreach=True)
        page = self.net.page.adapters[0].up.weight.grad.norm()
        decoder = self.net.layers[0].gate.weight.grad.norm()
        report = torch.cat((stats, torch.stack((norm, page, decoder)).double()))
        torch._assert_async(torch.isfinite(report).all(), "Invalid loss or gradient")
        self.opt.step()
        return report, n, draw
