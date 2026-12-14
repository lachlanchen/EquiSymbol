"""Align both frozen stroke encoders with the earlier contextual training images."""

from __future__ import annotations
from time import perf_counter
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
import sys

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from radial.stream_script_ink import images, ARMS, RANK
from research import train_stream_hands as prior
from research import observe_stream_reading_layer as optical
from research import examine_stream_script_ink as ink
from research.stream_legend import read, write, sha
from research.emit_stream_excerpts import bound

PUBLIC = ink.HERE / "fusion"
LOCAL = ink.LOCAL / "fusion"
OUT = PUBLIC / "observations.json"
FILES = LOCAL / "features"
DESIGN = "7953a6113522af689a479449435f976f884624b99b2a7f9dfa679f571a62190a"
BASE = "627458e17f75a5d28e32f40a05273b257543ab34492f2ed3f04875d545d178be"
PARENTS = (
    "dcc757a065ecaac64d0e80ac4e483872fdc5fec1da1ca20b9870e1788138fbc4",
    "669abfc99fc8f746538a40a36e6c0b133458feccde49ccb4ba83b6c4183ca487",
)
SCRIPT = "research/observe_stream_joined_ink.py"
WIDTH = RANK + 3


def policy():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def costs(start):
    info = bound(start)
    if info["wall_seconds"] > 10800:
        raise RuntimeError("Exceeded time allowance")
    return info


def bind():
    if not __debug__ or sha(PUBLIC / "design.md") != DESIGN:
        raise ValueError("Unexpected protocol")
    pre = prior.sealed("hands", BASE)
    weights = ink.fit.networks(*PARENTS)
    assert pre["steps"] == 30081 and pre["ink"]["total"] == 33790510
    return dict(
        protocol=DESIGN,
        script=sha(SCRIPT),
        control=BASE,
        observations=pre["observations"],
        parents=dict(zip(ARMS, PARENTS, strict=True)),
        weights={k: v["weights"] for k, v in zip(ARMS, weights, strict=True)},
        code={
            p: sha(p)
            for p in (
                ink.SCRIPT,
                prior.SOURCE,
                optical.HERE,
                "radial/stream_script_ink.py",
                "research/emit_stream_excerpts.py",
            )
        },
    )


def checked(pin, arm):
    if arm not in ARMS or not pin or sha(OUT) != pin:
        raise ValueError("Missing observation pin")
    x = read(OUT)
    assert x["bindings"] == bind()
    assert sha(FILES / (arm + ".safetensors")) == x["measurements"][arm]
    assert not x["cost"]["swap"]
    return x


@torch.inference_mode()
def main(pin):
    t = perf_counter()
    if pin != DESIGN or OUT.exists() or FILES.exists():
        raise ValueError("Use one fresh measurement")
    LOCAL.mkdir(parents=True, exist_ok=True)
    policy()
    fixed = bind()
    initial, _ = prior.contract(fixed["observations"])
    optical.verify(initial["observations"])
    manifest = prior.sight.source.verified(sha(prior.sight.source.CARD))
    poses = optical.verify_plates(optical.PLATES)
    n = manifest["records"]
    assert n == 938185
    runlog = {}
    with prior.prior.job(0.76) as run, TemporaryDirectory(dir=LOCAL) as tmp:
        dev = run.device
        assert run.world == 1 and "4090" in torch.cuda.get_device_name()
        nets = {arm: ink.reader(arm, dev) for arm in ARMS}
        hand = load_file(str(prior.sight.FILE))["observations"]
        printbank = load_file(str(optical.FEATURES_DIR / "fit.safetensors"))
        imprint = printbank["frozen"]
        assert imprint.shape == (optical.FORMS, poses["fit_images"], 384)
        matrices = {
            k: dict(
                hand=torch.empty(n, WIDTH, dtype=torch.float16),
                printed=torch.empty(*imprint.shape[:2], WIDTH, dtype=torch.float16),
            )
            for k in ARMS
        }
        totals = {}
        stream = sha256()

        def observe(method, planes, dest, past):
            stream.update(planes.tobytes())
            coarse = (torch.from_numpy(planes[:, :256].copy()).float() / 255).half()
            assert torch.equal(past[:, 128:], coarse)
            x = images(torch.from_numpy(planes).to(dev))
            for arm, net in nets.items():
                z, logits = net.observe(x)
                both = torch.cat((z, logits.softmax(-1)), -1).cpu().half()
                matrices[arm][method][dest] = both
                if method not in totals:
                    totals[method] = {}
                if arm not in totals[method]:
                    uncached, style = net(x[:8])
                    reference = 32 * (z[:8] @ net.directions().T)
                    assert torch.equal(uncached.argmax(1), reference.argmax(1))
                    drift = float((reference - uncached).abs().max())
                    assert drift < 1e-3
                    assert float((style - logits[:8]).abs().max()) < 1e-3
                    totals[method][arm] = dict(checked=len(style), drift=drift)

        started = perf_counter()
        with (prior.sight.source.FOLDER / "planes.bin").open("rb") as f:
            for j in range(0, n, 1024):
                planes = np.frombuffer(f.read(1024 * 2560), "u1").reshape(-1, 2560).copy()
                sl = slice(j, j + len(planes))
                observe("hand", planes, sl, hand[sl])
                if not j % 131072:
                    print("hand", j, round(perf_counter() - t, 2), flush=True)
            assert not f.read(1)
        runlog["hand"] = perf_counter() - started
        begin = perf_counter()
        order = []
        generator = torch.Generator(device=dev).manual_seed(optical.SEED)
        offset = 0
        for name, *_ in optical.TYPE:
            with np.load(optical.FOLDER / (name + ".npz"), allow_pickle=False) as file:
                raw = file["pixels"]
                ix = torch.from_numpy(file["indices"].astype("i8"))
            order.append(ix)
            assert len(raw) == len(ix) == poses["drawings"][name]
            for j in range(0, len(raw), 1024):
                page = raw[j : j + 1024]
                sl = slice(offset + j, offset + j + len(page))
                for k in range(optical.FORMS):
                    v = optical.alter(page, k, dev, generator)
                    coarse = optical.coarse(v[:, 0]).reshape(len(v), 256)
                    planes = np.concatenate((coarse, v[:, 1].reshape(len(v), -1)), axis=1)
                    observe("printed", planes, (k, sl), imprint[k, sl])
            offset += len(raw)
            print("typeface", name, offset, round(perf_counter() - t, 2), flush=True)
        assert offset == poses["fit_images"]
        assert torch.equal(optical.lookup(order, 34840), printbank["style"])
        runlog["print"] = perf_counter() - begin
        pins = {}
        for arm, st in matrices.items():
            for data in st.values():
                for part in data.reshape(-1, WIDTH).split(4096):
                    assert part.isfinite().all()
                    assert ((part[:, RANK:].float().sum(-1) - 1).abs() < 1e-3).all()
            name = Path(tmp) / (arm + ".safetensors")
            save_file(st, str(name))
            pins[arm] = sha(name)
            assert all(torch.equal(st[k], v) for k, v in load_file(str(name)).items())
        assert bind() == fixed
        card = dict(
            bindings=fixed,
            checks=totals,
            measurements=pins,
            observed=stream.hexdigest(),
            hand=n,
            print_positions=offset * optical.FORMS,
            components=WIDTH,
            seconds=runlog,
            cost=costs(t),
        )
        Path(tmp).rename(FILES)
    write(OUT, card)
    print("terminal", sha(OUT), card["hand"], card["print_positions"], card["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
