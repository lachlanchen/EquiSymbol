"""Terminal line fits, each trained from the registered pixels, without article or reply IDs."""

from hashlib import sha256
from math import cos, pi
from time import perf_counter
import sys

import numpy as np
from safetensors.torch import save
import torch

from equisymbol.optics import OpticalInput
from equisymbol.relations import DEFAULT
from radial.ilm import line_net as net
from research.line_eye import material as press, objective as loss, sources as data
from research.stream_legend import sha, write, read
from research.stream_runtime import job
from research.stream_foreign_features import resources
from research.train_stream_corpus import energy


PLAN = "156280a4565a5fa8ed0fc4facc86186cf8e742dd304fc712ea6e3204cb9f199c"
TRAIN = "19ae0542340e810261d194f3a7c060ae056ab6fbfbdf1b83443cd535f43fe252"
BROWSER = "a91ea15d2232cc6e192db23bb7c57c310980756d1f99a1df5c56dcd2caced63d"
REF = "38ae4f6cfcef5e60a0129e93846b8bdd93ff6351a955eae50f4970510971b99e"
SEED = 8125241
BATCH = 224
EPOCHS = 14
N = 184800
LENGTH = 3236086
BIND = (
    "research/line_eye/material.py",
    "research/line_eye/train.py",
    "research/line_eye/objective.py",
    "research/line_eye/sources.py",
    "radial/ilm/line_geometry.py",
    "radial/ilm/line_net.py",
    "equisymbol/code.py",
    "equisymbol/optics.py",
    "equisymbol/relations.py",
    "radial/ilm/compact_lookup.py",
    "radial/ilm/miniature.py",
    "radial/ilm/impressions.py",
    "radial/ilm/tokens.py",
    "radial/ilm/paper.py",
    "radial/ilm/language.py",
    "research/stream_legend.py",
    "research/stream_runtime.py",
    "research/train_stream_corpus.py",
    "research/stream_foreign_features.py",
)


def files(arm):
    if arm not in net.METHODS:
        raise ValueError("Expected one declared arm")
    return data.PUBLIC / (arm + ".json"), data.LOCAL / (arm + ".safetensors")


def bindings(arm, plan):
    if (
        not __debug__
        or plan != PLAN
        or sha(data.PUBLIC / "protocol.md") != PLAN
        or sha(data.BROWSER) != BROWSER
        or sha(press.MATERIAL) != TRAIN
    ):
        raise ValueError("Need registered source hashes")
    path, digest = DEFAULT
    assert sha(path) == digest and sha(press.PLATE) == press.TILES and press.KEYS + 1 == net.ALPHABET
    return dict(
        protocol=PLAN,
        material=TRAIN,
        browser=BROWSER,
        press=press.TILES,
        rendered=REF,
        alphabet=digest,
        method=arm,
        seed=SEED,
        batch=BATCH,
        passes=EPOCHS,
        files={name: sha(name) for name in BIND},
    )


def verified(arm, pin):
    header, binary = files(arm)
    if not pin or sha(header) != pin:
        raise ValueError("Authentication failed")
    x = read(header)
    if (
        x["bindings"] != bindings(arm, PLAN)
        or x["weights"] != sha(binary)
        or x["steps"] != EPOCHS * (N // BATCH)
    ):
        raise ValueError("Bound experiment changed")
    return x


def prior(device):
    eye = OpticalInput(device=device).index
    assert eye.slots == tuple(range(net.ALPHABET - 1)) and eye.references[0].fingerprint == REF
    a = eye._vectors[0].detach().clone()
    assert a.shape == (net.ALPHABET - 1, net.FEATURES) and not a.requires_grad
    z = torch.cat((a.new_zeros((1, net.FEATURES)), a))
    return z, dict(
        table=sha256(z.cpu().numpy().tobytes()).hexdigest(),
        parameters=sum(p.numel() for p in eye.encoder.parameters()),
    )


def training_pixels(device):
    # Authenticate the original raw arrays. No development rows or labels are loaded.
    def values(name, shape, dtype, kind=None):
        y = np.memmap(press.STORE / name, mode="c", dtype=dtype)
        assert y.size == np.prod(shape)
        if kind is not None:
            y = y.astype(kind)
        return torch.from_numpy(y.reshape(shape)).to(device)

    lines = values("lines.u8", (N, 32, press.WIDTH), "u1")
    labels = values("labels.u16", (N, press.CAP), "<u2", "i4")
    points = values("centers.f32", (N, press.CAP, 2), "<f4")
    count = (labels > 0).sum()
    assert int(count) == LENGTH and 0 == int(labels.min()) and int(labels.max()) <= net.ALPHABET
    assert int(((points[..., 1] > 0) ^ (labels != 0)).sum()) == 0
    assert int((labels == 1).sum()) == 350144 and torch.isfinite(points).all()
    return (lines, labels, points)


def rate(k, total):
    n = max(1, total // 24)
    if k < n:
        return 0.003 * (0.01 + 0.99 * (k + 1) / n)
    return 0.00003 + 0.00297 * (1 + cos(pi * (k - n) / (total - 1 - n))) / 2


def state(net):
    return save({k: t.detach().cpu().contiguous() for k, t in net.state_dict().items()})


def train(arm, plan):
    t = perf_counter()
    header, binary = files(arm)
    if header.exists() or binary.exists():
        raise FileExistsError(header)
    bound = bindings(arm, plan)
    meta = press.verify(TRAIN)
    assert meta["rows"] == N and N % BATCH == 0
    # No model selection. All methods start with the same body and localize the same lines.
    with job(0.70) as gpu:
        assert gpu.world == 1 and gpu.master
        before = energy(gpu.gpus)
        device = gpu.device
        pictures = training_pixels(device)
        book = loss.targets(device)
        eye = eye_meta = None
        if arm in ("predict", "exchange"):
            eye, eye_meta = prior(device)
        torch.manual_seed(SEED)
        model = loss.Student(arm).to(device=device, memory_format=torch.channels_last)
        trunk = sha256(state(model.reader.body)).hexdigest()
        info = net.encoder_parameters(model.reader)
        info["training"] = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(
            model.parameters(), lr=0.003, weight_decay=0.02, betas=(0.9, 0.98), fused=True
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
            log = torch.zeros((len(loss.MARKERS),), device=device, dtype=torch.float64)
            norms = torch.zeros(n, dtype=torch.float32, device=device)
            for j in range(n):
                pack = [v.index_select(0, batch[j]) for v in pictures]
                lr = rate(k, n * EPOCHS)
                opt.param_groups[0]["lr"] = lr
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    err, obs = model(*pack, rng, book, eye)
                err.backward()
                norms[j] = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 3.0, error_if_nonfinite=True, foreach=True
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
                clipped=int((norms > 3.0).sum()),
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
        assert cost["wall_seconds"] < 10800 and cost["allocated"] < 18 * (1 << 30) and not cost["swap"]
        assert bound == bindings(arm, plan)
        # Serialize only the deployable network. The auxiliary target predictor is discarded.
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
