"""One further stage on the original visual reader. No test pages in the optimizer."""

from hashlib import sha256
from time import perf_counter
import sys

import numpy as np
import torch

from radial.ilm import line_net as net
from research.line_eye import material as press, objective as loss, train as old
from research.line_context import reprint, objective, screens
from research.line_context.reprint import SEED, PUBLIC, LOCAL, PLAN, RECIPE
from research.stream_legend import sha, write, read
from research.stream_runtime import job
from research.stream_foreign_features import resources
from research.train_stream_corpus import energy

PARENT = "e406ff61bf63ac627edf83e38e80883d3c388e1131d8608963a49d5d6251a523"
WEIGHTS = "bb30b4bd7f6430140f80a38be85be67512ab6cb91c62b8812e13ba6f767f88ab"
ARMS = ("repeat", "print", "context", "rotate")
N, BATCH, LENGTH = old.N, old.BATCH, old.LENGTH
EPOCHS = 16
BIND = (
    *old.BIND,
    "research/line_context/reprint.py",
    "research/line_context/screens.py",
    "research/line_context/objective.py",
    "research/line_context/train.py",
)


def files(arm):
    if arm not in ARMS:
        raise ValueError("Expected a registered continuation")
    return PUBLIC / (arm + ".json"), LOCAL / (arm + ".safetensors")


def bindings(arm, material, browser):
    files(arm)
    if (
        not __debug__
        or sha(RECIPE) != PLAN
        or sha(reprint.NOTE) != material
        or sha(screens.BROWSER) != browser
        or old.verified("predict", PARENT)["weights"] != WEIGHTS
    ):
        raise ValueError("Expected original sources, parent and sealed panels")
    return dict(
        protocol=PLAN,
        parent=PARENT,
        weights=WEIGHTS,
        original=old.TRAIN,
        paired=material,
        browser=browser,
        method=arm,
        seed=SEED,
        batch=BATCH,
        passes=EPOCHS,
        files={p: sha(p) for p in BIND},
    )


def verified(arm, pin):
    header, binary = files(arm)
    if not pin or sha(header) != pin:
        raise ValueError("Authentication failed")
    x = read(header)
    b = x["bindings"]
    if (
        b != bindings(arm, b["paired"], b["browser"])
        or x["weights"] != sha(binary)
        or x["steps"] != EPOCHS * (N // BATCH)
        or x["parameters"]["total"] != 247220
    ):
        raise ValueError("Bound continuation changed")
    return x


def rate(k, total):
    return 0.3 * old.rate(k, total)


def other(device, labels):
    ink = np.memmap(reprint.PAIR / "lines.u8", mode="c", dtype="u1", shape=(N, 32, press.WIDTH))
    sites = np.memmap(reprint.PAIR / "centers.f32", mode="c", dtype="<f4", shape=(N, press.CAP, 2))
    alt = torch.from_numpy(sites).to(device)
    assert torch.equal(alt[..., 1] > 0, labels != 0) and torch.isfinite(alt).all()
    assert alt[..., 0].min() >= 0 and alt[..., 0].max() < press.WIDTH
    return torch.from_numpy(ink).to(device), alt


@torch.no_grad()
def directions(parent, pictures, size=BATCH):
    """FP32 reference state at the physical centre of each original nonspace."""
    raw, labels, points = pictures
    assert not parent.training and not any(p.requires_grad for p in parent.parameters())
    start = perf_counter()
    result = points.new_zeros((*labels.shape, net.SPAN))
    digest = sha256()
    count = 0
    rows = torch.arange(size, device=raw.device)[:, None]
    for i in range(0, len(raw), size):
        part = slice(i, i + size)
        a = raw[part].float() * (1 / 255.0)
        _, h = parent(a)
        indices = (points[part, :, 0] / net.STRIDE).long()
        seen = labels[part] > 1
        v = h[rows[: len(a)], indices]
        result[part] = v.masked_fill(~seen[:, :, None], 0.0)
    sizes = torch.linalg.vector_norm(result, dim=-1)
    assert torch.isfinite(sizes).all() and torch.equal(sizes > 0, labels > 1)
    count = int((sizes > 0).sum())
    for group in result.split(4096):
        digest.update(group.contiguous().cpu().numpy())
    return result, dict(
        sha256=digest.hexdigest(),
        width=net.SPAN,
        bytes=result.numel() * result.element_size(),
        parameters=net.encoder_parameters(parent)["total"],
        sites=count,
        dtype=str(result.dtype),
        seconds=perf_counter() - start,
    )


state = old.state


def train(arm, material, browser):
    t = perf_counter()
    header, binary = files(arm)
    if header.exists() or binary.exists():
        raise FileExistsError(header)
    bound = bindings(arm, material, browser)
    meta = press.verify(old.TRAIN)
    assert meta["rows"] == N and N % BATCH == 0 and N % 4 == 0
    reprint.verify(material)
    screens.load(browser)
    with job(0.70) as gpu:
        assert gpu.world == 1 and gpu.master
        before = energy(gpu.gpus)
        device = gpu.device
        pictures = old.training_pixels(device)
        extra = None if arm == "repeat" else other(device, pictures[1])
        book = loss.targets(device)
        parent = net.load(old.files("predict")[1], WEIGHTS, device=device)
        torch.manual_seed(SEED)
        model = objective.Matched(parent).to(device=device, memory_format=torch.channels_last)
        assert all(torch.equal(p, parent.state_dict()[k]) for k, p in model.reader.state_dict().items())
        trunk = sha256(state(model.reader.body)).hexdigest()
        info = net.encoder_parameters(model.reader)
        info["training"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert info["training"] == info["total"] == 247220
        teacher = eye_meta = rotation = None
        if arm in ("context", "rotate"):
            teacher, eye_meta = directions(parent, pictures)
            assert eye_meta["sites"] == LENGTH - 350144
        if arm == "rotate":
            rotation = objective.Rotation(pictures[1].cpu().numpy())
        del parent
        opt = torch.optim.AdamW(
            model.parameters(), lr=0.0009, weight_decay=0.02, betas=(0.9, 0.98), fused=True
        )
        rng = torch.Generator(device=device).manual_seed(SEED + 31)
        n = N // BATCH
        history = []
        print("start", arm, info, "teacher", eye_meta, "body", trunk, flush=True)
        torch.cuda.synchronize()
        ready = perf_counter()
        previous = ready
        k = 0
        for epoch in range(EPOCHS):
            order = np.random.Generator(np.random.PCG64(SEED + epoch)).permutation(N)
            batch = torch.as_tensor(order, device=device).view(n, BATCH)
            if rotation is not None:
                addresses, check = rotation.epoch(SEED + 100003 + epoch)
                move = torch.from_numpy(addresses).to(device=device)
            else:
                move = check = None
            log = torch.zeros((len(loss.MARKERS),), device=device, dtype=torch.float64)
            norms = torch.zeros(n, dtype=torch.float32, device=device)
            for j in range(n):
                rows = batch[j]
                pack = [v.index_select(0, rows) for v in pictures]
                if extra is not None:
                    replace = objective.alternate(rows, epoch)[:, None, None]
                    pack[0] = torch.where(replace, extra[0].index_select(0, rows), pack[0])
                    pack[2] = torch.where(replace, extra[1].index_select(0, rows), pack[2])
                ref = (
                    None
                    if teacher is None
                    else (
                        teacher.index_select(0, rows)
                        if move is None
                        else teacher.flatten(0, 1)[move.index_select(0, rows)]
                    )
                )
                lr = rate(k, n * EPOCHS)
                opt.param_groups[0]["lr"] = lr
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    err, obs = model(*pack, rng, book, ref)
                err.backward()
                norms[j] = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True, foreach=True
                )
                opt.step()
                k += 1
                log += obs
                if j == 0 and epoch == 0:
                    print("first", loss.summarize(obs, 1), resources(t), flush=True)
            assert torch.isfinite(log).all() and torch.isfinite(norms).all()
            stats = loss.summarize(log, n)
            assert stats["positions"] + stats["hidden"] == LENGTH
            stop = perf_counter()
            row = dict(
                epoch=epoch + 1,
                steps=k,
                order=sha256(order.tobytes()).hexdigest(),
                rng=sha256(rng.get_state().numpy().tobytes()).hexdigest(),
                learning_rate=lr,
                peak_gradient=float(norms.max()),
                clipped=int((norms > 1.0).sum()),
                rotation=check,
                duration=stop - previous,
                stats=stats,
            )
            previous = stop
            history.append(row)
            print("trained", epoch + 1, k, round(row["duration"], 2), stats, flush=True)
        final = model.reader.eval().requires_grad_(False)
        assert all(torch.isfinite(z).all() for z in final.state_dict().values())
        bits = state(final)
        digest = sha256(bits).hexdigest()
        torch.cuda.synchronize()
        end = perf_counter()
        after = energy(gpu.gpus)
        cost = resources(t)
        assert cost["wall_seconds"] < 1800 and cost["allocated"] < 18 * (1 << 30) and not cost["swap"]
        assert bound == bindings(arm, material, browser)
        # Serialize only the deployable network. The frozen reference and the alternate press are training-only.
        tmp = binary.with_suffix(".saving")
        with tmp.open("xb") as f:
            f.write(bits)
        check = net.load(tmp, digest)
        assert all(
            torch.equal(check.state_dict()[key], v.cpu()) for key, v in final.state_dict().items()
        )
        tmp.rename(binary)
        assert sha(binary) == digest
        write(
            header,
            dict(
                bindings=bound,
                original_uses=N * EPOCHS // (1 if arm == "repeat" else 4),
                alternate_uses=0 if arm == "repeat" else N * EPOCHS * 3 // 4,
                initial=trunk,
                teacher=eye_meta,
                parameters=info,
                history=history,
                steps=k,
                seconds_in_loop=end - ready,
                board=[before, after],
                cost=cost,
                weights=digest,
                bytes=len(bits),
                torch=str(torch.__version__),
                cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(),
            ),
        )
        print("done", arm, sha(header), cost, flush=True)


if __name__ == "__main__":
    train(*sys.argv[1:])
