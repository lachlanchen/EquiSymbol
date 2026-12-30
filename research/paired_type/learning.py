"""One fixed mixed-script course. No question or test-informed spelling priors."""

from hashlib import sha256
import math
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load, save
from rapidfuzz.distance import Levenshtein

from equisymbol import (
    paired_type as p,
    paper_search as app,
    visual_grid as g,
    line_encoder as enc,
)
from research.printed_lines import learning as old, study as former
from . import material as m, study as s, loss
from .study import c

BATCH = 96
PERIOD = m.N // 48
EPOCHS = 12
TOTAL = EPOCHS * PERIOD
RNG = 30270119


def files(pin):
    return [
        *m.files(),
        *m.advance_english(),
        s.R / "learning.py",
        s.R / "loss.py",
        "equisymbol/paired_type.py",
        "tests/test_paired_type.py",
        former.R / "strips.py",
        former.R / "learning.py",
        c.check(app.ENGINE, app.LINE),
        c.check(s.path("material"), pin),
    ]


def rate(step):
    if not 1 <= step <= TOTAL:
        raise ValueError(step)
    if step <= 768:
        return 0.0008 * (step / 768)
    return 0.00004 + 0.00038 * (1 + math.cos(math.pi * (step - 768) / (TOTAL - 768)))


def order():
    rng = np.random.default_rng(RNG + 1)
    rows = []
    for _ in range(EPOCHS):
        a, b = [rng.permutation(m.N).reshape(-1, 48) for _ in range(2)]
        rows.append(np.concatenate([a, m.N + b], axis=1))
    v = np.asarray(rows, "<i4").reshape(TOTAL, BATCH)
    assert np.all((v[:, :48] < m.N) & (v[:, 48:] >= m.N))
    for chunk in v.reshape(EPOCHS, -1):
        assert np.array_equal(np.sort(chunk), np.arange(2 * m.N))
    return v, sha256(v.tobytes()).hexdigest()


def arrays(data):
    en = former.read("strips", s.SCREENS)
    latin, code = old.arrays(en)
    full = 2 * m.N + 2 * m.EXTRA
    height, width = data["sizes"]
    raw = np.fromfile(s.file(data, m.IMAGES), dtype="u1").reshape(-1, height, width)
    assert len(raw) == m.N + 2 * m.EXTRA
    x = torch.empty((full, height, width), dtype=torch.uint8, device="cuda")
    x[: m.N].copy_(latin)
    del latin
    x[m.N :].copy_(torch.from_numpy(raw))
    del raw
    y = np.zeros((full, m.old.LENGTH + 1), "<i4")
    y[: m.N] = code
    target = y[: m.N, 1:]
    target[target == g.EXT] = int(data["literal"])
    y[m.N :, 0] = m.LENGTH
    y[m.N :, 1 : m.LENGTH + 1] = np.fromfile(
        s.file(data, m.CODES), dtype="<u2"
    ).reshape(-1, m.LENGTH)
    v = y[:, 0]
    assert y[:, 1:].min() == 0 and y.max() < g.SIZE and v.min() > 0
    assert np.array_equal(y[:, 1:] > 0, np.arange(y.shape[1] - 1)[None, :] < v[:, None])
    equal = (y[:, 2:] > 0) & (y[:, 2:] == y[:, 1:-1])
    assert np.max(v + equal.sum(1)) <= width // m.a.STRIDE
    return x, y


def payload(model):
    return save({k: t.cpu().contiguous() for k, t in model.state_dict().items()})


def parameters(model):
    return dict(
        camera=old.parameters(model),
        extension=old.parameters(model.refine),
        shared=old.parameters(model) - old.parameters(model.refine),
    )


def restore(arm, raw, model, x):
    fresh = p.Eye(arm)
    fresh.load_state_dict(load(raw), strict=True)
    assert old.code(fresh) == old.code(model)
    assert all(torch.isfinite(t).all() for t in fresh.state_dict().values())
    fresh.to(device="cuda", memory_format=torch.channels_last).eval()
    with torch.inference_mode():
        v, a = model.eval()(x)
        w, b = fresh(x)
        assert torch.equal(a, b)
        return float((v - w).abs().max())


def section():
    return np.concatenate(
        [np.arange(32, dtype="i4") + i for i in (0, m.N, m.N + m.REAL)]
    )


def compare(codes, labels):
    n = edits = exact = length = kept = 0
    for item, row in zip(codes, labels, strict=True):
        view = old.decode(item)
        target = row[1 : 1 + row[0]].tolist()
        n += 1
        length += len(view)
        kept += len(target)
        diff = Levenshtein.distance(view, target)
        exact += int(diff == 0)
        edits += diff
    return dict(
        n=n, exact=exact, proposed=length, marks=kept, edits=edits, cer=edits / kept
    )


def diagnostic(model, x, y):
    at = section()
    t = perf_counter()
    code = loss.encode(y[at], x.device)
    model.eval()
    with torch.inference_mode():
        p0, h = model.read(x[at])
        nll = loss.objective(p0, h, model.refine, code)
        v, ids = p.joint_choice(p0, h, model.refine)
    model.train()
    assert torch.isfinite(v).all() and torch.isfinite(nll)
    pred = ids.cpu().tolist()
    scores = [compare(pred[i : i + 32], y[at[i : i + 32]]) for i in range(0, 96, 32)]
    return dict(
        nll=float(nll),
        english=scores[0],
        chinese=scores[1],
        balanced=scores[2],
        seconds=perf_counter() - t,
    )


def initialize():
    torch.manual_seed(RNG)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = False


class Fit:
    def __init__(self, arm):
        initialize()
        self.net = p.Eye(arm)
        reference = enc.Eye()
        reference.load_state_dict(
            load(c.check(app.ENGINE, app.LINE).read_bytes()), strict=True
        )
        missing, extra = self.net.load_state_dict(reference.state_dict(), strict=False)
        assert (
            sorted(missing) == ["refine.layer.bias", "refine.layer.weight"]
            and not extra
        )
        self.net.to(device="cuda", memory_format=torch.channels_last).train()
        self.initial = old.code(self.net)
        self.params = list(self.net.parameters())
        self.opt = torch.optim.AdamW(
            self.params, lr=rate(1), weight_decay=0.01, fused=True
        )
        self.arm = arm

    def step(self, i, x, y):
        self.opt.zero_grad(set_to_none=True)
        self.opt.param_groups[0]["lr"] = rate(i)
        code = loss.encode(y, x.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            coarse, h = self.net.read(x)
            aim = loss.objective(coarse, h, self.net.refine, code)
        aim.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.params, 2.0, foreach=True)
        stats = torch.stack([aim.detach(), norm]).cpu().tolist()
        if not np.isfinite(stats).all():
            raise FloatingPointError((i, stats))
        self.opt.step()
        return stats
