"""One set of attention and feed-forward weights serves both directions."""

from hashlib import sha256

import torch
from safetensors.torch import load_file
from equisymbol import tied_writing as pen
from research.context_writing import engine as context
from research.glyph_law.student import engine as student
from research.glyph_context import train as learned
from research.stream_legend import sha, read
from . import news
from research.folded_writing.engine import steps

PUBLIC, LOCAL = news.PUBLIC, news.LOCAL
PROTOCOL = "3a0893d0e762d113c4eb2a5e548d9759a394e55b43d96e49109debcbbfce42cb"
CORRECTION = "86f279de22d0dd890c8ee2181897d8a5089dafe5c3fc1f39bd1219734d8d3c0b"
TRIAL = PUBLIC / "trial.json"
REPORT = PUBLIC / "fit.json"
ROOT = LOCAL / "trained"
SEED = 602991
FULL = 165707
SHORT = 60280
SPREAD = 192
ADMIT = 23400
LIMIT = 26100
TRIAL_SECONDS = 1800
PEAKS = dict(page=0.0006, decoder=0.00016, paint=0.00008)
SOURCES = (
    "equisymbol/tied_writing.py",
    "research/tied_writing/engine.py",
    "research/tied_writing/train.py",
    "research/tied_writing/news.py",
    "research/folded_writing/engine.py",
    "research/folded_writing/train.py",
    "radial/stream_visible_reply.py",
    "radial/stream_visual_encoder.py",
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
    source = student.src.LOCAL / "shared/writer.safetensors"
    assert sha(source) == meta["teacher"]["weights"] == student.small.WEIGHTS
    bank = student.src.pictures()
    teacher = pen.Writer(canvas=pen.small_pen.model.glyph_law.Shared(bank))
    teacher.load_state_dict(load_file(str(source)), strict=True)
    assert student.src.state(teacher) == meta["teacher"]["selected"]
    torch.manual_seed(SEED)
    net = pen.new(bank)
    keep = pen.inherit(net, teacher)
    return (
        net.train().requires_grad_(True).to(device),
        teacher.eval().requires_grad_(False).to(device),
        keep,
    )


@torch.no_grad()
def identical(net, teacher, b):
    """On the teacher's page memory both causal histories must start identically."""
    scene = teacher.encode(b.pixels[:2].float(), b.roles[:2])
    y = type(b.history)(*(f[:2, :4] for f in b.history))
    base = teacher.decode(scene, y)[0]
    init = net.decode(scene, y)[0]
    assert torch.equal(base, init) and torch.isfinite(init).all()
    return sha256(init.cpu().contiguous().numpy().tobytes()).hexdigest()


class Worker:
    def __init__(self, data, meta):
        self.net, self.teacher, kept = initial(data.device, meta)
        self.data = data
        self.opt = optimizer(self.net)
        self.tutor = student.PartitionTutor(self.net.paint, self.teacher.paint)
        self.initial = student.src.state(self.net)
        self.kept = kept
        self.fixed = dict(
            teacher=student.src.state_hash(self.teacher),
        )
        assert self.fixed["teacher"] == meta["teacher"]["selected"]["state"]
        assert self.initial["parameters"] == pen.PEN_SIZE
        assert not set(self.net.parameters()).intersection(self.teacher.parameters())
        assert len(self.opt.param_groups) > 1
        self.identity = identical(self.net, self.teacher, student.sample(data, 0, 0)[0])

    def check(self):
        pen.check(self.net)
        assert not self.teacher.training and not any(
            p.grad is not None or p.requires_grad for p in self.teacher.parameters()
        )
        assert student.src.state_hash(self.teacher) == self.fixed["teacher"]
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
        page = self.net.page.layers[0].qkv.up.weight.grad.norm()
        decoder = self.net.layers[0].gate.weight.grad.norm()
        report = torch.cat((stats, torch.stack((norm, page, decoder)).double()))
        torch._assert_async(torch.isfinite(report).all(), "Invalid loss or gradient")
        self.opt.step()
        return report, n, draw
