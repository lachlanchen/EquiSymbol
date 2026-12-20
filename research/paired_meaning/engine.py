"""Use the same teacher, strokes and drawing likelihood as the Tied writer."""

from math import ceil, cos, pi
import numpy as np
import torch
from torch import nn

from research.tied_writing import engine as origin
from research.tied_writing import train as parent
from research.stream_legend import sha, read
from . import course as c
from . import prediction as aux

student = origin.student
pen = origin.pen
learn = student.learn
PARENT = origin.ROOT / "writer.safetensors"
BASE_DECISION = origin.PUBLIC / "decision.json"
RATES = dict(page=0.00012, decoder=0.000032, paint=0.000016, predictor=0.0006)
NAMES = (
    "supervised",
    "transferred",
    "visual",
    "context",
    "request_hits",
    "joint_hits",
    "sign_hits",
    "sign_ties",
    "sign_margin",
    "marginal_hits",
    "order_fee",
    "identity_gain",
    "sign_gain",
    "joint_gain",
    "aux_nll",
    "scaled",
    "writer_norm",
    "predictor_norm",
)
CODE = (
    "research/paired_meaning/engine.py",
    "research/paired_meaning/train.py",
    "research/glyph_law/engine.py",
    "research/glyph_law/fit.py",
    "research/train_stream_corpus.py",
    "research/train_stream_pages.py",
    "research/glyph_law/student/engine.py",
    "research/tied_writing/engine.py",
    "research/tied_writing/train.py",
    "research/tied_writing/decision.py",
    "research/stream_runtime.py",
    "equisymbol/tied_writing.py",
    "equisymbol/partition.py",
    "radial/stream_visible_reply.py",
    "radial/stream_visual_encoder.py",
    "research/stream_visual_pretraining.py",
)


def binding(schedule, fit, decision):
    if (
        not __debug__
        or not fit
        or sha(c.OUT) != schedule
        or sha(BASE_DECISION) != decision
    ):
        raise ValueError("Bind the paired course and the original terminal decision")
    receipt = parent.validated(fit)
    terminal = read(BASE_DECISION)
    assert (
        terminal["fit"] == fit
        and terminal["inventory"]["writer_weights"] == sha(PARENT) == receipt["weights"]
    )
    assert sha("research/tied_writing/decision.py") == terminal["code"]
    assert (
        receipt["steps"] == origin.FULL
        and receipt["variant"]["parameters"] == pen.PEN_SIZE
    )
    assert receipt["teacher"] == student.small.WEIGHTS
    source = read(c.OUT)["bindings"]
    assert source == c.links(source["panel"])
    return dict(
        schedule=schedule,
        fit=fit,
        decision=decision,
        weights=receipt["weights"],
        teacher=receipt["teacher"],
        state=receipt["variant"],
        seed=c.SEED,
        rates=RATES,
        coefficient=aux.WEIGHT,
        torch=str(torch.__version__),
        code={f: sha(f) for f in CODE},
    )


def factor(n, total):
    if not 1 <= n <= total or total < 2:
        raise ValueError("Invalid step")
    warm = ceil(0.03 * total)
    return (
        n / warm if n <= warm else 0.54 + 0.46 * cos(pi * (n - warm) / (total - warm))
    )


def frame(y, length, width):
    """An unprompted user field from the original training answer. No inferred spans."""
    k = len(length)
    t = length.astype("int64")
    if (
        k < 1
        or len(y) != k
        or width % 4
        or width > 4096
        or int(t.max()) + 3 > width
        or t.min() <= 1
        or t.max() > y.shape[1]
    ):
        raise ValueError("Need complete target pictures")
    end = c.data.END
    tail = np.arange(y.shape[1])[None] - (t[:, None] - 1)
    if (
        y.shape[1] + 3 > width
        or np.any((tail < 0) & ((y >= end) | (y < 0)))
        or np.any((tail == 0) & (y != end))
        or np.any((tail > 0) & (y != c.data.PAD))
    ):
        raise ValueError("Invalid answer controls or padding")
    data = np.full((k, width), c.data.PAD, dtype="<i4")
    data[:, 0:2] = end + 1, end + 2
    data[:, 2 : 2 + y.shape[1]] = y
    data[np.arange(k), t + 2] = end + 3
    return data


def reference(data, i, lane, width):
    ids, ghost = data.plan.half(i, lane)
    ids = ids[:-1] if ghost else ids
    if len(ids) < aux.MINIMUM or not width:
        raise ValueError("An answer comparison needs at least four real rows")
    reader = data.archive.reader
    rows = data.archive.pages["fit"][ids]
    _, y = reader.archive.gather(
        reader.tokens, rows, int(rows["s"].max()), int(rows["t"].max())
    )
    return frame(y, rows["t"], width)


def print_field(view, ids):
    positions = torch.from_numpy(ids).to(view.place, non_blocking=True)
    flags = (positions - c.data.END + 1).clamp_min(0).long()
    safe = positions.masked_fill(flags != learn.pen.CELL, c.data.END)
    slots = view.lookup[safe].long()
    torch._assert_async((slots >= 0).all(), "Unknown reference picture")
    x = view.views(slots, "print", None).masked_fill(
        (flags != learn.pen.CELL).unsqueeze(-1), 0.0
    )
    x[..., 128:] = learn.as_bytes(x[..., 128:]).float() / 255.0
    return x, flags


@torch.no_grad()
def target(teacher, data, k, lane, width):
    ids = reference(data, k, lane, width)
    x, roles = print_field(data.views, ids)
    page = teacher.encode(x, roles)
    return page.visible, page.cells


class Observe:
    """Retain the ordinary source memory exactly once without altering the writer."""

    def __init__(self, net):
        self.net = net
        self.input = None

    def encode(self, x, r):
        if self.input is not None:
            raise RuntimeError("Repeated source read")
        out = self.net.encode(x, r)
        self.input = (out.visible, out.cells)
        return out

    def __getattr__(self, name):
        return getattr(self.net, name)


def models(device, assets):
    bank = student.src.pictures()
    teacher = pen.Writer(canvas=pen.small_pen.model.glyph_law.Shared(bank))
    file = student.src.LOCAL / "shared/writer.safetensors"
    if sha(file) != assets["teacher"]:
        raise ValueError("Changed instructor")
    teacher.load_state_dict(origin.load_file(str(file)), strict=True)
    teacher = teacher.eval().requires_grad_(False).to(device)
    writer = (
        pen.restore(PARENT.read_bytes(), assets["weights"], bank, device)
        .train()
        .requires_grad_(True)
    )
    assert student.src.state(writer) == assets["state"]
    torch.manual_seed(c.SEED)
    probe = aux.Predictor().to(device)
    return nn.ModuleDict(dict(writer=writer, predictor=probe)), teacher


def optimizer(group):
    opt = origin.optimizer(group.writer)
    for decay in (True, False):
        weights = [p for p in group.predictor.parameters() if (p.ndim >= 2) == decay]
        opt.add_param_group(
            dict(kind="predictor", params=weights, weight_decay=0.08 if decay else 0.0)
        )
    assert set(p for r in opt.param_groups for p in r["params"]) == set(
        group.parameters()
    )
    return opt


def size(plan, extra, k, lane):
    n = int(plan.batch[k]["n"])
    real = (n + 1 - lane) // 2
    return real if int(extra[k]["target"]) and real >= aux.MINIMUM else 0


def account(s, loss, rows, active):
    return torch.cat(
        (
            s.counts(),
            s.gains(),
            torch.stack([loss.detach() * rows, loss.detach() * active * aux.WEIGHT]),
        )
    ).double()


class Student:
    def __init__(self, env, extra, assets, mode):
        if mode not in aux.MODES:
            raise ValueError(mode)
        self.mode = mode
        self.data, self.extra = env, extra
        self.trainable, self.teacher = models(env.device, assets)
        self.net, self.probe = self.trainable.writer, self.trainable.predictor
        self.tutor = student.PartitionTutor(self.net.paint, self.teacher.paint)
        self.opt = optimizer(self.trainable)
        self.fixed = student.src.state_hash(self.teacher)
        assert self.fixed == read(origin.TRIAL)["meta"]["teacher"]["selected"]["state"]
        self.initial = student.src.state_hash(self.trainable)

    def check(self):
        assert not self.teacher.training
        assert all(
            not p.requires_grad and p.grad is None for p in self.teacher.parameters()
        )
        assert not set(self.teacher.parameters()).intersection(
            self.trainable.parameters()
        )
        assert student.src.state_hash(self.teacher) == self.fixed
        return dict(
            initial=self.initial,
            teacher=self.fixed,
            writer_parameters=pen.check(self.net)["total"],
            predictor_parameters=sum(p.numel() for p in self.probe.parameters()),
        )

    def half(self, k, lane, *, audit=False):
        data = self.data
        b, index, truth, active = student.sample(data, k, lane)
        n = size(data.plan, self.extra, k, lane)
        rng = torch.Generator(device=data.device).manual_seed(
            c.SEED + 10000000 + 2 * k + lane
        )
        item = Observe(self.net)
        report = {}
        with torch.autocast(
            "cuda",
            dtype=torch.bfloat16,
            enabled=torch.device(data.device).type == "cuda",
        ):
            loss, terms = student.guided_loss(
                item, self.teacher, self.tutor, b, index, truth, rng
            )
            if n:
                # Target data enter only after computing the entire ordinary loss.
                ref, mask = target(
                    self.teacher, data, k, lane, int(self.extra[k]["target"])
                )
                visible, valid = item.input
                assert len(mask) == n
                scores = self.probe(visible[:n], valid[:n], ref, mask, self.mode)
                forecast = scores.loss()
                if audit:
                    report = self.verify(
                        k, lane, visible, valid, ref, mask, n, forecast, scores
                    )
                loss = loss + aux.WEIGHT * active * forecast
                summary = account(scores, forecast, n, active)
            else:
                summary = terms.new_zeros(12, dtype=torch.float64)
        return loss, torch.cat((terms.double(), summary)), active, len(truth), n, report

    def verify(
        self, k, lane, visible, valid, target_states, target_mask, n, forecast, scores
    ):
        data = self.data
        source_grad = torch.autograd.grad(
            forecast, visible, allow_unused=True, retain_graph=True
        )[0]
        if self.mode == "practice":
            assert source_grad is None
            g = torch.autograd.grad(
                forecast,
                tuple(self.net.parameters()),
                allow_unused=True,
                retain_graph=True,
            )
            assert all(p is None for p in g)
            norm = 0.0
        else:
            norm = float(source_grad.float().norm())
            assert 0.0 < norm < 1.0e6
        assert not target_states.requires_grad
        # Reversing both halves on every physical target negates the signed component.
        with torch.no_grad():
            z = self.probe(
                visible[:n],
                valid[:n],
                target_states.flip(1),
                target_mask.flip(1),
                self.mode,
            )
            drift = max(
                float((x - y).abs().max()) for x, y in zip(scores, z[::-1], strict=True)
            )
            assert drift < 0.0001
            # Independent conversion using the ordinary visual input routine.
            ids = reference(data, k, lane, int(self.extra[k]["target"]))
            dummy = np.zeros((len(ids), 1, 4), dtype="<i4")
            dummy[..., 0] = learn.pen.IGNORE
            b = learn.observe(
                ids, dummy, data.views, c.SEED, mode="print", training=False
            )
            x, r = print_field(data.views, ids)
            assert torch.equal(x, b.pixels) and torch.equal(r, b.roles)
            assert torch.equal(target_mask, r == learn.pen.CELL)
        return dict(
            step=k,
            lane=lane,
            real=n,
            source_gradient=norm,
            flip_error=drift,
            reference="byte-identical to original print input",
            isolation=True,
        )

    def update(self, k, *, audit=False):
        n = int(self.data.plan.batch[k]["active"])
        alpha = factor(k + 1, len(self.data.plan.batch))
        for group in self.opt.param_groups:
            group["lr"] = alpha * RATES[group["kind"]]
        self.opt.zero_grad(set_to_none=True)
        steps = draws = matches = 0
        stats = 0
        checks = []
        for lane in (0, 1):
            loss, row, active, count, m, check = self.half(k, lane, audit=audit)
            steps += active
            draws += count
            matches += m
            if check:
                checks.append(check)
            (loss * (1.0 / n)).backward()
            stats = stats + row
            del loss, row
        assert n == steps > 0
        writer_norm = nn.utils.clip_grad_norm_(self.net.parameters(), 1.0, foreach=True)
        if matches:
            pred_norm = nn.utils.clip_grad_norm_(
                self.probe.parameters(), 1.0, foreach=True
            )
        else:
            pred_norm = torch.zeros_like(writer_norm)
        out = torch.cat((stats, torch.stack((writer_norm, pred_norm)).double()))
        assert out.shape == (len(NAMES),)
        torch._assert_async(torch.isfinite(out).all(), "Divergence")
        self.opt.step()
        return out, n, draws, matches, checks
