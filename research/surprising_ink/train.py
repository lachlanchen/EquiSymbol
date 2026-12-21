"""Train paired optical gap predictors with equal initial states and windows."""

from dataclasses import asdict
from hashlib import sha256
import math
import sys
import numpy as np
from safetensors.torch import save
import torch
import torch.nn.functional as F

from equisymbol.visual_dialogue.gap_reader import GapReader, Shape
from research.stream_runtime import job
from research.follow_ink import machine
from . import study as s
from .study import c

DATA = s.W / "training"
GROUPS = ("wikipedia-zh", "minimind")
PROOF = "b0d05b64ced4263ab734af302ff17277165f6e721d2932e5f78ba0029207b6ab"
WARM = 512
UPDATES = 20480
BATCH = 256
TAKE = 16
TRIAL = 32
PLAN = dict(
    updates=UPDATES,
    warm=WARM,
    batch=BATCH,
    steps=s.MAXLEN,
    take=TAKE,
    lr=[0.0008, 0.00008],
    betas=[0.9, 0.95],
    clip=1.0,
    decay=0.1,
    seed=s.SEED,
)


def draw(table, sizes, updates, seed, batch=BATCH, take=TAKE, pad=s.V):
    """Each draw has a corpus address, a face, and 16 distinct nonpadding gaps.

    Make the complete schedule before fitting so capture or kernel randomness
    cannot change the training examples. Save an exact digest of every draw.
    """
    d = table.device
    gen = torch.Generator(device=d).manual_seed(seed)
    if len(sizes) != 2 or sum(sizes) != len(table) or batch % 2:
        raise ValueError("Matched halves")
    lengths = (table != pad).int().sum(dim=1)
    if lengths.min() < take:
        raise ValueError("At least 16 live targets per row")
    half = (updates, batch // 2)
    a = torch.randint(sizes[0], half, device=d, generator=gen, dtype=torch.int)
    b = (
        torch.randint(sizes[1], half, device=d, generator=gen, dtype=torch.int)
        + sizes[0]
    )
    samples = torch.empty((updates, batch, take + 2), device=d, dtype=torch.int)
    samples[:, :, 0] = torch.cat((a, b), 1)
    samples[:, :, 1] = torch.randint(
        2, (updates, batch), device=d, generator=gen, dtype=torch.int
    )
    # Keep temporary arrays bounded independent of the schedule length.
    pos = torch.arange(table.shape[1], device=d)
    hashes = sha256()
    real = 0
    for chunk in samples.split(256):
        n = lengths[chunk[:, :, 0]]
        real += int(n.sum())
        z = torch.rand((*n.shape, len(pos)), device=d, generator=gen)
        z.masked_fill_(pos >= n.unsqueeze(-1), -1.0)
        slots = z.topk(take, dim=-1).indices
        if (slots >= n.unsqueeze(-1)).any():
            raise AssertionError("Selected padding")
        chunk[:, :, 2:] = slots
        hashes.update(chunk.cpu().numpy().tobytes())
    return samples, dict(
        draws=hashes.hexdigest(),
        real_cells=real,
        selected=int(samples[:, :, 2:].numel()),
        sans_rows=int((samples[:, :, 1] == 0).sum()),
    )


def permutation(which, classes=s.V):
    p = np.arange(classes, dtype=np.int64)
    if which == "permutation":
        np.random.Generator(np.random.PCG64(s.SEED)).shuffle(p[1:])
    elif which not in ("meaning", "trial"):
        raise ValueError("Unknown intervention")
    return p


def weights(tag):
    if tag not in ("meaning", "permutation"):
        raise ValueError(tag)
    return s.WEIGHTS / (tag + ".safetensors")


def rate(i):
    if not 1 <= i <= UPDATES:
        raise ValueError("Update number")
    if i <= WARM:
        return PLAN["lr"][0] * i / WARM
    p = (i - WARM) / (UPDATES - WARM)
    return PLAN["lr"][1] + 0.5 * (PLAN["lr"][0] - PLAN["lr"][1]) * (
        1.0 + math.cos(p * math.pi)
    )


def streams(q, d):
    s.check(q["files"], DATA)
    sizes = [q["groups"][group]["windows"] for group in GROUPS]
    table = torch.empty((sum(sizes), s.MAXLEN), device=d, dtype=torch.int32)
    start = 0
    for name, n in zip(GROUPS, sizes, strict=True):
        raw = np.memmap(DATA / (name + ".u16"), dtype="<u2", mode="r").reshape(
            n, s.MAXLEN
        )
        for j in range(0, n, 1 << 16):
            block = raw[j : j + (1 << 16)].astype(np.int32)
            if (
                block.max() > s.V
                or ((block[:, :-1] == s.V) & (block[:, 1:] != s.V)).any()
            ):
                raise ValueError("Padding must follow actual words")
            table[start : start + len(block)].copy_(torch.from_numpy(block))
            start += len(block)
    with np.load(DATA / "atlas.npz") as z:
        atlas = z["ink"]
    if atlas.shape != (2, s.V, 20, 20) or start != len(table):
        raise ValueError("Input shapes")
    return table, sizes, atlas


def fingerprint(model):
    h = sha256()
    for name, buf in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(buf.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def example(sample, stock, library, pad):
    rows = stock[sample[:, 0]]
    face = sample[:, 1, None]
    pos = sample[:, 2:].long()
    mask = rows == pad
    x = library[face, rows.masked_fill(mask, 0)]
    targets = rows.gather(1, pos).long()
    return x, mask, pos, targets


def groups(net):
    return [
        dict(
            params=[v for v in net.parameters() if (v.ndim >= 2) == mat],
            weight_decay=PLAN["decay"] if mat else 0.0,
        )
        for mat in (True, False)
    ]


@torch.no_grad()
def test_blind(net, raw):
    x, mask, pos, targets = raw
    x, mask = x[:4], mask[:4]
    mid = 7
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        y = net(x, mask)
        other = x.clone()
        other[:, mid] = 255 - x[:, mid]
        alt = net(other, mask)
    assert torch.equal(alt[:, mid], y[:, mid])
    change = float((alt.float() - y.float()).abs().max())
    if not change > 0:
        raise ValueError("No context response")
    exact = net(x, mask)
    err = float((exact - y).abs().max())
    if not math.isfinite(err) or err > 0.5:
        raise ValueError("BF16 optical check")
    return dict(
        position=mid,
        own_equal=True,
        largest_neighbour_change=change,
        maximum_logit_discrepancy_bf16=err,
    )


def train(tag, measures, device, match=None):
    n = TRIAL if tag == "trial" else UPDATES
    stock, sizes, atlas = streams(measures, device)
    # Only the input assignment changes. The output alphabet never moves.
    change = permutation(tag)
    library = torch.as_tensor(np.ascontiguousarray(atlas[:, change]), device=device)
    samples, checks = draw(stock, sizes, n, s.SEED)
    torch.manual_seed(s.SEED)
    net = GapReader().to(device)
    checks.update(
        init=fingerprint(net),
        architecture=asdict(Shape()),
        plan=PLAN,
        training_sizes=sizes,
    )
    if match is not None and match["checks"] != checks:
        raise ValueError("Inconsistent training draws or initial state")
    k = sum(p.numel() for p in net.parameters())
    print("started", tag, n, k, sizes, checks["draws"], flush=True)
    gate = (
        test_blind(net, example(samples[0], stock, library, s.V))
        if tag == "trial"
        else None
    )

    alpha = torch.full((), rate(1), device=device)
    opt = torch.optim.AdamW(
        groups(net), lr=alpha, betas=tuple(PLAN["betas"]), fused=True, capturable=True
    )
    lrs = torch.tensor([rate(i + 1) for i in range(n)], device=device)
    subset = torch.empty_like(samples[0])
    statistics = torch.zeros(4, device=device)
    calls = torch.zeros((), device=device, dtype=torch.int64)

    def step():
        x, mask, pos, targets = example(subset, stock, library, s.V)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            score = net(x, mask, pos)
            value = F.cross_entropy(score.flatten(0, 1), targets.flatten())
        value.backward()
        g = torch.nn.utils.clip_grad_norm_(net.parameters(), PLAN["clip"], foreach=True)
        opt.step()
        present = targets != 0
        hit = (score.detach().argmax(-1) == targets) & present
        statistics.add_(
            torch.stack((value.detach(), g.detach(), hit.sum(), present.sum()))
        )
        calls.add_(1)

    events = []
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream())
    then = machine.sample(0)
    start = machine.now()
    first = 0
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        for j in range(n):
            subset.copy_(samples[j])
            alpha.copy_(lrs[j])
            if j < 4:
                step()
            else:
                if j == 4:
                    with torch.cuda.graph(graph, stream=stream):
                        step()
                graph.replay()
            if j in (0, 3, 4) or (j + 1) % 128 == 0 or j + 1 == n:
                loss, scale, hit, count = statistics.tolist()
                if int(calls) != j + 1 or not all(
                    map(math.isfinite, (loss, scale, hit, count))
                ):
                    raise FloatingPointError((tag, j, loss, scale))
                end = machine.now() - start
                entry = dict(
                    first=first + 1,
                    last=j + 1,
                    cumulative_s=end,
                    lr=float(alpha),
                    nats=loss / (j + 1 - first),
                    norm=scale / (j + 1 - first),
                    correct=int(hit),
                    known=int(count),
                )
                if abs(entry["lr"] - rate(j + 1)) > 1e-9:
                    raise ValueError("Rate mismatch")
                events.append(entry)
                print(
                    tag,
                    j + 1,
                    round(entry["nats"], 5),
                    round(hit / max(count, 1), 4),
                    round(end, 2),
                    flush=True,
                )
                statistics.zero_()
                first = j + 1
    torch.cuda.current_stream().wait_stream(stream)
    wall = machine.now() - start
    last = machine.sample(0)
    if len(opt.state) != len(list(net.parameters())) or {
        int(a["step"]) for a in opt.state.values()
    } != {n}:
        raise ValueError("Optimizer did not perform every update")
    state = {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}
    if not all(
        z.dtype == torch.float32 and torch.isfinite(z).all() for z in state.values()
    ):
        raise ValueError("Incomplete terminal model")
    if fingerprint(net) == checks["init"]:
        raise ValueError("Unchanged terminal model")
    summary = dict(
        checks=checks,
        train_s=wall,
        parameters=k,
        updates=n,
        batches=n,
        training_positions=n * BATCH * TAKE,
        cell_slots=n * BATCH * s.MAXLEN,
        sweeps_per_step=2,
        precision="BF16 with FP32 master parameters",
        history=events,
        assigned_fixed_nonopen=int((change[1:] == np.arange(1, s.V)).sum()),
        assignment=c.digest(change.tobytes()),
        optical_check=gate,
        training_j=machine.consumed(then, last),
        board_samples=[then, last],
        torch_version=str(torch.__version__),
        cuda_version=torch.version.cuda,
    )
    if tag == "trial":
        summary.update(
            discarded=True,
            final=fingerprint(net),
            tenure_estimate_s=(events[-1]["cumulative_s"] - events[2]["cumulative_s"])
            / (n - 5)
            * UPDATES,
        )
    else:
        summary.update(weights=c.install(weights(tag), lambda f: f.write(save(state))))
    return summary


def main(tag, data_pin, proof_pin, trial_pin=None, meaning_pin=None):
    if tag not in ("trial", "meaning", "permutation"):
        raise ValueError("Fit name")
    if tag != "trial" and weights(tag).exists():
        raise FileExistsError("Trained checkpoint exists")
    t = s.begin(tag, True)
    rec, b = s.load("train-data", data_pin)
    proof = s.A / "proof.json"
    if proof_pin != PROOF:
        raise ValueError("Theory receipt")
    src = "research/formal/GapOdds.lean"
    c.check(src, c.read(proof, proof_pin)["modules"][src]["source"])
    runtime = s.bindings(
        s.P / "train.py",
        s.M / "gap_reader.py",
        proof,
        src,
        "research/stream_runtime.py",
        "research/vision_paths.py",
        "research/follow_ink/machine.py",
    )
    links = b | runtime
    match = None
    if tag != "trial":
        trial, bt = s.load("trial", trial_pin)
        if (
            trial["data"] != data_pin
            or not trial["discarded"]
            or not runtime.items() <= bt.items()
        ):
            raise ValueError("Trial not from this program")
        links.update(bt)
    if tag == "permutation":
        match, bm = s.load("meaning", meaning_pin)
        if (
            match["trial"] != trial_pin
            or match["data"] != data_pin
            or not runtime.items() <= bm.items()
        ):
            raise ValueError("Paired run provenance")
        c.check(weights("meaning"), match["weights"])
        links.update(bm)
    with job(0.94) as run:
        if run.gpus != (0,):
            raise ValueError("Use the first single device")
        info = train(tag, rec, run.device, match)
        if tag != "trial" and info["checks"]["init"] != trial["checks"]["init"]:
            raise ValueError("Initial weights changed")
        gpu = run.usage()
    s.finish(
        tag,
        t,
        links,
        data=data_pin,
        trial=trial_pin,
        control_for=meaning_pin,
        gpu=gpu,
        **info,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
