"""Shared learning course and camera. The auxiliary branch never changes batch order."""

from copy import deepcopy
from hashlib import sha256
import math
import numpy as np
from time import perf_counter
import torch
import torch.nn.functional as F

from equisymbol import line_alphabet as a, line_encoder as enc
from . import strips as data, study as s

BATCH = 96
EPOCHS = 12
PERIOD = data.DRAW // BATCH
UPDATES = EPOCHS * PERIOD
DIAGNOSTIC = 64
SEED = 30270116
ARMS = ("lines", "predict")


def sources():
    return [
        *data.inputs(),
        s.R / "learning.py",
        "equisymbol/line_encoder.py",
        "tests/test_line_encoder.py",
    ]


def initialize():
    torch.manual_seed(SEED)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = False


def arrays(release):
    r = release
    assert r["count"] == data.DRAW and r["alphabet"] == a.alphabet_sha()
    x = np.fromfile(s.file(r, data.INK), dtype=np.uint8).reshape(
        data.DRAW, a.HEIGHT, a.WIDTH
    )
    y = np.fromfile(s.file(r, data.CODES), dtype=np.uint8).reshape(
        data.DRAW, data.LENGTH + 1
    )
    v = y[:, 0]
    assert v.min() >= 1 and v.max() <= data.LENGTH
    mask = np.arange(data.LENGTH)[None, :] < v[:, None]
    assert np.array_equal(np.nonzero(y[:, 1:]), np.nonzero(mask))
    assert y[:, 1:].max() < a.CLASSES and int(v.sum()) == r["marks"]
    image = torch.from_numpy(x).to("cuda")
    del x
    return image, y


def order():
    rng = np.random.default_rng(SEED)
    order = np.asarray([rng.permutation(data.DRAW) for _ in range(EPOCHS)], dtype="<i4")
    return order.reshape(UPDATES, BATCH), sha256(order.tobytes()).hexdigest()


def rate(i):
    if not 1 <= i <= UPDATES:
        raise ValueError(i)
    if i <= 512:
        return 0.001 * i / 512
    return 0.00005 + 0.00095 * 0.5 * (
        1 + math.cos(math.pi * (i - 512) / (UPDATES - 512))
    )


def code(model):
    digest = sha256()
    for key, v in model.state_dict().items():
        digest.update(key.encode())
        digest.update(v.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def parameters(model):
    return sum(p.numel() for p in model.parameters())


def labels(target):
    v = target[:, 0].astype(np.int32)
    cols = target[:, 1:]
    t = cols[np.arange(cols.shape[1])[None, :] < v[:, None]].astype(np.int32)
    return torch.from_numpy(t), torch.from_numpy(v)


def likelihood(scores, target):
    x = scores.float().log_softmax(-1).transpose(0, 1).contiguous()
    tokens, length = labels(target)
    # Native CTC consumes targets alongside the scores, lengths on host.
    tokens = tokens.to(device=x.device, dtype=torch.long)
    sizes = torch.full_like(length, x.shape[0])
    return F.ctc_loss(x, tokens, sizes, length, blank=0, reduction="mean")


def decode(symbols):
    return [
        int(z) for i, z in enumerate(symbols) if z and (i == 0 or z != symbols[i - 1])
    ]


def diagnostic(model, images, targets):
    model.eval()
    tic = perf_counter()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        v = model(images[:DIAGNOSTIC])
    loss = likelihood(v, targets[:DIAGNOSTIC]).item()
    pred = v.argmax(-1).cpu().tolist()
    expected = [y[1 : 1 + y[0]].tolist() for y in targets[:DIAGNOSTIC]]
    guessed = [decode(y) for y in pred]
    from rapidfuzz.distance import Levenshtein as ed

    edit = sum(ed.distance(a, b) for a, b in zip(guessed, expected, strict=True))
    exact = sum(a == b for a, b in zip(guessed, expected, strict=True))
    model.train()
    return dict(
        ctc=loss,
        edit=edit,
        marks=sum(map(len, expected)),
        exact=exact,
        seconds=perf_counter() - tic,
        proposals=sum(map(len, guessed)),
        rows=len(pred),
    )


class Fit:
    def __init__(self, arm):
        assert arm in ARMS
        initialize()
        self.arm = arm
        self.network = (
            enc.Eye().to(device="cuda", memory_format=torch.channels_last).train()
        )
        self.start = code(self.network)
        self.mentor = None
        self.head = None
        if arm == "predict":
            self.mentor = deepcopy(self.network).eval().requires_grad_(False)
            self.head = enc.Predictor().cuda().train()
        self.params = list(self.network.parameters()) + (
            [] if self.head is None else list(self.head.parameters())
        )
        self.rng = torch.Generator(device="cuda").manual_seed(SEED + 123)
        self.optimizer = torch.optim.AdamW(
            self.params, lr=rate(1), weight_decay=0.01, fused=True
        )

    def step(self, i, x, y):
        optim = self.optimizer
        optim.zero_grad(set_to_none=True)
        optim.param_groups[0]["lr"] = rate(i)
        lam = 0.2 * min(i / 1024, 1.0)
        m = self.network
        with torch.autocast("cuda", dtype=torch.bfloat16):
            local = m.scan(x)
            scores = m.score(m.context(local))
            if self.head is not None:
                mask = enc.positions(local, i, self.rng)
                pred = self.head(m, self.mentor, x, local, mask)
            else:
                pred = scores.new_zeros((), dtype=torch.float32)
        loss = likelihood(scores, y)
        target = loss + lam * pred
        target.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.params, 2.0, foreach=True)
        stats = torch.stack([loss.detach(), pred.detach(), norm]).cpu().numpy()
        if not np.isfinite(stats).all():
            raise FloatingPointError((i, stats.tolist()))
        optim.step()
        if self.mentor is not None:
            with torch.no_grad():
                torch._foreach_lerp_(
                    list(self.mentor.parameters()), list(m.parameters()), 0.005
                )
                # Copy nontrainable running moments; the EMA concerns fitted coordinates.
                for a0, b in zip(self.mentor.buffers(), m.buffers(), strict=True):
                    if a0.ndim != 2:
                        a0.copy_(b)
        return stats
