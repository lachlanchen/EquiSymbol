"""One canonical teacher embedding per FIT identity. No evaluation pictures."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys
import numpy as np
import torch
from research import emit_ilm_hands as optical, train_ilm_impressions as parent
from research.stream_legend import sha, read, write
from radial.ilm import mark_learning as course, mark_encoder as metric

data = parent.data
PUBLIC = data.PUB / "relations"
LOCAL = data.HOME / "relations"
PLAN = PUBLIC / "protocol.md"
TABLE = PUBLIC / "teachers.json"
BANK = LOCAL / "teacher"
ARCHIVE = data.PUB / "freeze.json"
PIN = "c6436b80f610b28612e4b5b026a173252db549b57c452b2bb4892b5f51c99888"
FILE = "3801fda6811c646ba90c9317ca32bfc88fd02346900b3ad61423f62fbedd4f23"
SOURCES = [Path(__file__), *optical.PROGRAMS, Path(metric.__file__), Path(parent.__file__)]


def config(prep, check):
    if not __debug__ or sha(PLAN) != PIN or sha(ARCHIVE) != FILE:
        raise ValueError("expected frozen plan and parent weights")
    ref = read(ARCHIVE)["binding"]
    base = parent.config(prep, check)
    assert prep == ref["preparation"] and check == ref["verification"]
    meta = data.access(prep, ("fit.u8",))
    assert meta["training"]["positions"] == 14831 and meta["training"]["images"] == 112062
    fits = {}
    for seed in course.SEEDS:
        tag = parent.tag("detached", seed)
        info = ref["fits"][tag]
        report = parent.FITS / (tag + ".json")
        assert (
            sha(report) == info["receipt"]
            and sha(parent.MODELS / (tag + ".safetensors")) == info["weights"]
        )
        a = read(report)
        assert a["config"] == base and a["arm"] == "detached" and a["seed"] == seed
        assert a["weights"] == info["weights"]
        fits[tag] = info
    return dict(
        protocol=PIN,
        preparation=prep,
        check=check,
        fit=meta["files"]["fit.u8"],
        teachers=fits,
        dependencies={str(k.resolve().relative_to(Path.cwd())): sha(k) for k in SOURCES},
    )


def stored(pin):
    if not __debug__ or sha(TABLE) != pin:
        raise ValueError("external teacher digest required")
    t = read(TABLE)
    b = t["bindings"]
    assert config(b["preparation"], b["check"]) == b
    assert set(t["files"]) == set(b["teachers"]) | {"qwen"}
    assert t["cost"]["allocated"] < 18 * 2**30 and not t["cost"]["swap"]
    for name, s in t["files"].items():
        assert sha(BANK / (name + ".npy")) == s["sha"]
        assert s["shape"] == [14831, 4096 if name == "qwen" else metric.DIM]
    return t


def array(arm, seed):
    if seed not in course.SEEDS:
        raise ValueError("expected registered seed")
    name = "qwen" if arm == "qwen" else parent.tag("detached", seed)
    a = np.load(BANK / (name + ".npy"), allow_pickle=False)
    assert a.shape == (14831, 4096 if arm == "qwen" else metric.DIM) and a.dtype == np.float32
    assert np.max(np.abs(np.linalg.norm(a, axis=1) - 1)) < 1e-5
    return a


@torch.inference_mode()
def extract(device, b, output):
    masks, _ = data.fit_images(b["preparation"])
    sample = torch.tensor(masks[:, 0].copy(), device=device)
    result = {}
    names = (*b["teachers"], "qwen")
    for name in names:
        t = perf_counter()
        if name == "qwen":
            f, info, verify = optical.extract("qwen", {}, device)
            check = verify(sample[:32])
        else:
            file = parent.MODELS / (name + ".safetensors")
            net = metric.load_encoder(file, b["teachers"][name]["weights"], device=device)
            info = dict(parameters=parent.size(net), sha=sha(file))

            def f(ink, encoder=net):
                return optical.native(encoder, ink)

            check = {}
        setup = optical.kernel.measure(t)
        t = perf_counter()
        raw = optical.encode(f, sample, uniform_tail=True)
        center = raw.mean(0, keepdim=True) if name == "qwen" else None
        z = optical.kernel.panel(raw, center)
        elapsed = optical.kernel.measure(t)
        optical.kernel.verify(z, len(masks))
        destination = output / (name + ".npy")
        np.save(destination, z.cpu().numpy(), allow_pickle=False)
        result[name] = dict(
            shape=list(z.shape),
            sha=sha(destination),
            bytes=destination.stat().st_size,
            setup=setup,
            encode=elapsed,
            validation=check,
            model=info,
            centered=center is not None,
            mean_norm=float(z.mean(0).norm()),
        )
        print(name, setup, elapsed, sha(destination), flush=True)
    return result


def main(prep, check):
    t = perf_counter()
    if TABLE.exists() or BANK.exists():
        raise FileExistsError(BANK)
    parent.check_limit()
    c = config(prep, check)
    LOCAL.mkdir(parents=True, exist_ok=True)
    with parent.job(0.72) as gpu, TemporaryDirectory(dir=LOCAL) as trial:
        parent.only_gpu(gpu)
        start = parent.energy(gpu.gpus)
        output = Path(trial) / "output"
        output.mkdir()
        files = extract(gpu.device, c, output)
        end = parent.energy(gpu.gpus)
        assert c == config(prep, check)
        usage = parent.resources(t)
        assert usage["wall_seconds"] < 5400 and not usage["swap"] and usage["allocated"] < 18 * 2**30
        output.rename(BANK)
        write(TABLE, dict(bindings=c, files=files, cost=usage, energy_mJ=[start, end]))
        print(sha(TABLE), usage)


if __name__ == "__main__":
    main(*sys.argv[1:])
