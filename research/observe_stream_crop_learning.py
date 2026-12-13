"""Preserve one shared physical feature cache for both crop fits."""

from __future__ import annotations

from hashlib import sha256
import sys
from time import perf_counter
import numpy as np
import torch

from radial.stream_typebank import embed
from radial.stream_reading_layer import FEATURES
from radial.stream_optical_words import OpticalReader
from research import prepare_stream_crop_transfer as test
from research import stream_crop_schedule as schedule
from research import observe_stream_reading_layer as lens
from research.stream_legend import sha, read, write
from research.stream_runtime import job
from research.stream_foreign_features import resources
from research.train_stream_corpus import energy

HERE = "research/observe_stream_crop_learning.py"
m = schedule.m
CARD = m.PUBLIC / "features.json"
VECTORS = m.STORE / "features.f16"
WIDTH = FEATURES + m.EXTRA


def pins():
    paths = [
        HERE,
        schedule.HERE,
        test.HERE,
        lens.HERE,
        "radial/stream_typebank.py",
        "radial/stream_optical_words.py",
        "radial/stream_reading_layer.py",
        "research/stream_runtime.py",
    ]
    return {p: sha(p) for p in paths}


def validate(pin):
    assert m.PARENT == sha(m.original.PUBLIC / "choice.json")
    if not pin or sha(CARD) != pin:
        raise ValueError("Original frozen observations required")
    r = read(CARD)
    assert r["bindings"] == pins()
    prep, v = schedule.verify(r["verification"], skip_images=True)
    assert r["training"] == v["print"]
    assert sha(m.TEST) == r["pages"] and sha(VECTORS) == r["observations"]
    assert VECTORS.stat().st_size == 2 * WIDTH * prep["totals"]["printed"]
    return r, prep, v


def numerical():
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def limits(run, begin):
    cost = resources(begin)
    assert (
        cost["allocated"] < 21 * 2**30
        and cost["cgroup_peak"] < 20 * 2**30
        and cost["wall_seconds"] < 5400
    )
    assert cost["swap"] == 0 and run.world == 1 and "4090" in cost["name"]
    return cost


@torch.inference_mode()
def extract(reader, x, radiometry):
    center = x[:, : 48**2].copy().reshape(-1, 48, 48)
    small = torch.from_numpy(x[:, 48**2 :].copy()).float() / 255
    level = torch.from_numpy(radiometry.copy()).float()
    eye = embed(reader.camera, center)
    return torch.cat((eye, small, level), dim=1).half()


def main(verify, pages):
    start = perf_counter()
    if not __debug__ or VECTORS.exists() or CARD.exists():
        raise ValueError("Check new destination")
    sig = pins()
    prep, proof = schedule.verify(verify)
    assert len(test.verify(pages))
    n = prep["totals"]["printed"]
    x = np.memmap(m.FOLDER / "matrix.u8", dtype="u1", mode="r", shape=(n, m.WIDTH))
    radiometry = np.memmap(m.FOLDER / "contrast.f16", dtype="<f2", mode="r", shape=(n, m.EXTRA))
    numerical()
    with job(0.56) as run:
        before = energy(run.gpus)
        assert run.world == 1 and "4090" in torch.cuda.get_device_name()
        reader = OpticalReader.load(m.PARENT, "reference", device=run.device)
        stage = VECTORS.with_suffix(".partial")
        h = sha256()
        feature = perf_counter()
        with stage.open("xb") as f:
            for i in range(0, len(x), 4096):
                q = slice(i, i + 4096)
                val = extract(reader, x[q], radiometry[q])
                assert val.shape == (len(x[q]), WIDTH) and val.isfinite().all()
                assert np.array_equal(val.numpy()[:, FEATURES:], radiometry[q])
                block = val.numpy().tobytes()
                h.update(block)
                f.write(block)
                if not i % 262144:
                    print(i, n, round(perf_counter() - feature, 3), flush=True)
        seconds = perf_counter() - feature
        # Independent batch boundaries. The exact half record comes from
        # 256-element batches. Record the effect of a different batch size.
        locations = np.arange(0, len(x), max(1, len(x) // 256))
        check = np.memmap(stage, dtype="<f2", mode="r", shape=(n, WIDTH))
        got = extract(reader, x[locations], radiometry[locations])
        err = (got.float() - torch.from_numpy(check[locations]).float()).abs()
        assert err.max().item() < 0.0015 and err[:, 128:].max().item() == 0
        drift = dict(samples=len(got), changed=int(torch.count_nonzero(err)), maximum=float(err.max()))
        assert stage.stat().st_size == 2 * n * WIDTH and sha(stage) == h.hexdigest()
        assert pins() == sig and sha(m.TEST) == pages and sha(schedule.VALID) == verify
        after = energy(run.gpus)
        cost = limits(run, start)
        stage.rename(VECTORS)
    result = dict(
        training=proof["print"],
        verification=verify,
        pages=pages,
        bindings=sig,
        observations=h.hexdigest(),
        parameters=sum(p.numel() for p in reader.camera.parameters()),
        positions=n,
        feature_width=WIDTH,
        seconds=seconds,
        recheck=drift,
        resources=cost,
        before=before,
        after=after,
    )
    write(CARD, result)
    print(sha(CARD), n, drift, cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
