"""Train one optical comparison from scratch. No names, galleries or held inputs in fitting."""

from hashlib import sha256
from pathlib import Path
import math
import os
import sys
from time import perf_counter

import numpy as np
from safetensors.torch import save_file
import torch
from torch import nn
from torch.nn import functional as F

from radial.glyph_sign import H, PRINT, GROUP
from radial.stream_open_sign import Eye, SCALE, DIM
from research import stream_open_sign_data as data
from research.stream_legend import read, write, sha
from research.stream_runtime import job, atomic_state
from research.train_stream_sign import mesh, jitter

PLAN = data.OUT / "protocol.md"
DESIGN = "4fbc0d113e1c94d972e8760444b67fc8bc27fce8cbf802b776cff81fa3527d03"
INPUT = "60fa962872b15c8f9781e21e5032b13dba5f1958e51532788ae8f6a04922dfac"
ARMS = ("ordinary", "paired", "all")
SEED = 843006
N = 49152
B = 448
PAIRS = 192
WARMUP = 1024
KNOWN = 32

BIND = (
    "research/stream_runtime.py",
    "research/train_stream_open_sign.py",
    "research/train_stream_sign.py",
    "radial/glyph_line.py",
    "radial/glyph_sign.py",
    "radial/stream_open_sign.py",
    str(data.REPORT),
    str(PLAN),
)


def paths(arm):
    if arm not in ARMS:
        raise ValueError("Unknown arm")
    return (
        data.OUT / (arm + ".json"),
        data.LOCAL / (arm + ".safetensors"),
        data.LOCAL / (arm + "-resume.pt"),
    )


def pins():
    if sha(PLAN) != DESIGN or sha(data.REPORT) != INPUT:
        raise ValueError("Study changed")
    return {p: sha(p) for p in BIND}


def reviewed(arm, pin):
    out, file, _ = paths(arm)
    if not pin or sha(out) != pin:
        raise ValueError("Unsealed training")
    receipt = read(out)
    assert receipt["arm"] == arm and receipt["pins"] == pins() and sha(file) == receipt["weights"]
    assert receipt["history"][-1]["step"] == N and receipt["selection"] == INPUT
    return receipt


def target(arm, decision):
    if arm == "all":
        f = data.OUT / "choice.json"
        if not decision or sha(f) != decision:
            raise ValueError("Full fit requires a frozen development choice")
        choice = read(f)
        assert choice["setting"] == "partial" and choice["chosen"] in ARMS[:2]
        for a in ARMS[:2]:
            reviewed(a, choice["fits"][a])
        assert choice["chosen"] == max(ARMS[:2], key=lambda k: choice["correct"][k])
        return "full", choice["chosen"] == "paired"
    if arm not in ARMS[:2] or decision:
        raise ValueError("Invalid partial experiment")
    return "partial", arm == "paired"


def schedules(y, nprint, updates=N):
    rng = np.random.default_rng(SEED + 1)
    n = len(y)
    ids = np.arange(n)
    freq = np.bincount(y)
    count = freq[y]
    a = np.empty(updates * 160, np.int32)
    for k in range(0, len(a), n):
        a[k : k + n] = rng.permutation(n)[: len(a) - k]
    mass = count ** (-0.5)
    rare = rng.choice(n, size=(updates, 32), p=mass / mass.sum()).astype(np.int32)
    source = np.concatenate([a.reshape(updates, 160), rare], axis=1)
    # Place each row in its class block. Sample nonzero cyclic offsets when possible.
    ordered = np.argsort(y, kind="stable").astype(np.int32)
    inverse = np.empty(n, np.int32)
    inverse[ordered] = ids
    origin = (np.cumsum(freq) - freq)[y].astype(np.int32)
    width = count[source].astype(np.int32)
    step = rng.integers(0, np.maximum(width - 1, 1), dtype=np.int32) + 1
    offset = origin[source]
    other = ordered[offset + (inverse[source] - offset + step) % width]
    assert not np.any((other == source) & (width > 1)) and np.array_equal(y[source], y[other])
    paper = rng.integers(0, nprint, (updates, 3 * KNOWN), dtype=np.int32)
    return np.concatenate([source, other, paper], axis=1)


def digest(tensor):
    return sha256(np.ascontiguousarray(tensor).tobytes()).hexdigest()


def state_hash(model):
    h = sha256()
    for k, p in model.state_dict().items():
        h.update(k.encode())
        h.update(p.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def disturb(ink, grid):
    n = len(ink)
    # Interpolate a coarse displacement field. One pixel in the normalized grid is 2/H.
    residual = (torch.rand((n, 2, 4, 4), device=ink.device) * 2 - 1) * (4 / H)
    motion = F.interpolate(residual, size=(H, H), mode="bilinear", align_corners=False)
    gain = (torch.rand((n, 1, 1, 1), device=ink.device) - 0.35).clamp_min(0) / 0.65
    warped = F.grid_sample(
        ink,
        grid[:2].T.reshape(1, H, H, 2) + (motion * gain).permute(0, 2, 3, 1),
        mode="bilinear",
        align_corners=False,
    )
    return jitter(torch.where(gain > 0, warped, ink), grid)


class Source:
    def __init__(self, setting, device):
        src = np.load(data.LOCAL / (setting + ".npz"))
        self.device = device
        plan = schedules(src["labels"], len(src["letters"]))
        self.order = digest(plan)
        self.same = int((plan[:, :PAIRS] == plan[:, PAIRS : 2 * PAIRS]).sum())
        self.ticket = torch.from_numpy(plan).to(device)
        earlier = np.memmap(data.TARGET / "fit.u8", mode="r", dtype=np.uint8).reshape(-1, H, H)
        self.early = torch.from_numpy(earlier[src["rows"]]).to(device)
        paper = np.load(data.DERIVED)["ink"]
        self.printed = torch.from_numpy(paper[src["prints"]]).to(device)
        self.labels = torch.as_tensor(src["labels"], device=device, dtype=torch.long)
        self.letters = torch.as_tensor(src["letters"], device=device, dtype=torch.long)
        self.stages = torch.as_tensor(src["stages"], device=device, dtype=torch.long)
        self.ignore = torch.full((KNOWN,), -100, dtype=torch.long, device=device)
        self.extra = torch.tensor([PRINT, GROUP], device=device).repeat_interleave(KNOWN)
        self.grid = mesh(device)

    def at(self, i):
        r = self.ticket[i - 1].long()
        old = r[: 2 * PAIRS]
        modern = r[2 * PAIRS :]
        a, b, c = self.printed[modern].split(KNOWN)
        pair = torch.cat((b, c), -1)
        half = F.avg_pool2d(pair[:, None].float(), (2, 2)).squeeze(1)
        line = F.pad(half, (0, 0, H // 4, H // 4))
        line = torch.where(
            torch.rand((KNOWN, 1, 1), device=self.device) < 0.5, line, line.transpose(1, 2)
        )
        x = torch.cat([self.early[old], a, line]).reshape(B, 1, H, H).float() / 255.0
        y = torch.cat([self.labels[old], self.letters[modern[:KNOWN]], self.ignore])
        k = torch.cat([self.stages[old], self.extra])
        return disturb(x, self.grid), y, k


def pair_loss(left, right, a, b):
    """All repeated positive labels share probability. Never treat the other positives as negatives."""
    scores = 16.0 * (left @ right.T)
    mask = a[:, None] == b[None, :]
    ok = scores.masked_fill(~mask, float("-inf"))
    return 0.5 * sum((torch.logsumexp(scores, d) - torch.logsumexp(ok, d)).mean() for d in (0, 1))


def margin_scores(z, table, y):
    sim = F.linear(z, F.normalize(table.float()))
    wrong = y < 0
    # Negative rows carry no identity cost.
    delta = torch.where(wrong, 0.0, -0.08)
    adjusted = sim.scatter_add(1, y.clamp_min(0)[:, None], delta[:, None])
    return sim, adjusted * SCALE


class Training(nn.Module):
    def __init__(self, labels):
        super().__init__()
        self.eye = Eye()
        self.table = nn.Parameter(torch.randn(labels, DIM) * 0.04)

    def forward(self, x, y, k, add):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z, stage = self.eye(x)
        sim, scores = margin_scores(z, self.table, y)
        ident = F.cross_entropy(scores, y)
        period = F.cross_entropy(stage, k)
        s = PAIRS
        paired = pair_loss(z[:s], z[s : s * 2], y[:s], y[s : s * 2])
        loss = ident + 0.35 * period
        if add:
            loss = loss + 0.5 * paired
        with torch.no_grad():
            top = (sim[: 2 * s].argmax(1) == y[: s * 2]).float().mean()
        return loss, torch.stack([ident.detach(), period.detach(), paired.detach(), top])


def rate(i):
    return 0.0024 * min(i / WARMUP, 0.52 + 0.48 * math.cos(max(i - WARMUP, 0) * math.pi / (N - WARMUP)))


def admit():
    root = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].strip(
        "/"
    )
    if (
        not __debug__
        or int((root / "memory.max").read_text()) > 12 * 2**30
        or int((root / "memory.swap.max").read_text()) != 0
    ):
        raise ValueError("Optical fitting needs bounded memory and no swap")
    return root


def train(owner, arm, decision):
    start = perf_counter()
    cg = admit()
    out, weights, ckpt = paths(arm)
    if out.exists() or weights.exists() or owner.world != 1:
        raise ValueError("This fit is closed")
    setting, add = target(arm, decision)
    inputs = data.verify(INPUT)
    names = inputs["counts"]["settings"][setting]["labels"]
    seal = pins()
    device = owner.device
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(SEED)
    source = Source(setting, device)
    module = Training(names).to(device, memory_format=torch.channels_last)
    initial = state_hash(module)
    opt = torch.optim.AdamW(
        module.parameters(), lr=rate(1), betas=(0.9, 0.96), weight_decay=0.025, fused=True
    )
    normal = paths("ordinary")[0]
    if arm == "paired":
        assert read(normal)["initial"] == initial and read(normal)["draws"] == source.order
    params = sum(p.numel() for p in module.parameters())
    visual = params - module.table.numel()
    bound = dict(
        arm=arm,
        paired=add,
        setting=setting,
        initial=initial,
        pins=seal,
        draws=source.order,
        selection=INPUT,
        seed=SEED,
        params=params,
        eye=visual,
        batch=B,
        steps=N,
        decision=decision,
    )
    step = 0
    elapsed = 0.0
    history = []
    if ckpt.exists():
        saved = torch.load(ckpt, map_location="cpu", weights_only=True)
        assert saved["bound"] == bound and saved["step"] % 4096 == 0
        module.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        torch.cuda.set_rng_state(saved["rng"])
        step, elapsed, history = saved["step"], saved["elapsed"], saved["history"]
        del saved
    print("begin", arm, step, params, visual, source.order, flush=True)
    first_time = perf_counter() - start
    ready = perf_counter()
    last = step
    totals = torch.zeros(5, device=device)
    for i in range(step + 1, N + 1):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = rate(i)
        x, y, k = source.at(i)
        loss, metrics = module(x, y, k, add)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(module.parameters(), 4.0)
        opt.step()
        totals[:4] += metrics
        totals[4] += grad.detach()
        if i % 512 == 0 or i in (8, 32, 128):
            a, b, c, d, e = (totals / (i - last)).tolist()
            if not math.isfinite(a + b + c + d + e):
                raise ValueError("Nonfinite objective or gradient")
            seconds = perf_counter() - ready + elapsed
            history.append(
                dict(
                    step=i,
                    rate=rate(i),
                    identity=a,
                    stage=b,
                    pair=c,
                    train_top1=d,
                    grad=e,
                    seconds=seconds,
                )
            )
            print(i, round(a, 4), round(b, 4), round(c, 4), round(d, 5), round(seconds, 1), flush=True)
            last = i
            totals.zero_()
            if i % 4096 == 0 and i < N:
                atomic_state(
                    ckpt,
                    dict(
                        bound=bound,
                        step=i,
                        elapsed=seconds,
                        history=history,
                        model=module.state_dict(),
                        optimizer=opt.state_dict(),
                        rng=torch.cuda.get_rng_state(),
                    ),
                )
    # Emit the eye on its own. The comparison table is never needed for reading.
    tmp = weights.with_suffix(".part")
    save_file({k: v.contiguous() for k, v in module.eye.state_dict().items()}, str(tmp))
    os.replace(tmp, weights)
    table = weights.with_suffix(".table.npy")
    np.save(table, module.table.detach().cpu().numpy())
    report = dict(
        **bound,
        history=history,
        weights=sha(weights),
        bytes=weights.stat().st_size,
        head=sha(table),
        head_bytes=table.stat().st_size,
        same_drawing_pairs=source.same,
        historical_exposures=2 * PAIRS * N,
        printed_controls=2 * KNOWN * N,
        setup=first_time,
        total_seconds=perf_counter() - start + elapsed,
        gpu=owner.usage(),
        peak_bytes=int((cg / "memory.peak").read_text()),
        swap=int((cg / "memory.swap.peak").read_text()),
    )
    assert report["gpu"][0]["peak"] < 14 * 2**30 and report["swap"] == 0
    write(out, report)
    print("sealed", sha(out), sha(weights), flush=True)


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4) or sys.argv[2] != INPUT:
        raise SystemExit("arm, source SHA-256, [full choice SHA-256]")
    with job(fraction=0.56) as owner:
        train(owner, sys.argv[1], sys.argv[3] if len(sys.argv) > 3 else None)
