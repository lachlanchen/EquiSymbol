"""Encode ten blind conditions and commit to the entire cosine matrix before scoring."""

from __future__ import annotations
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys

import numpy as np
import torch
from radial.ilm import mark_encoder as enc, mark_learning as plan
from research import prepare_ilm_impressions as data, train_ilm_impressions as training
from research.stream_legend import sha, write, read

FREEZE = data.PUB / "freeze.json"
PATH = data.HOME / "blind"
CASES = tuple(training.tag(k, s) for s in plan.SEEDS for k in plan.ARMS)
METHODS = ("raw", *CASES)
BANKS = ("calibration", "transfer")
RASTERS = BANKS + data.PANELS
NAMES = tuple(x + ".u8" for x in RASTERS)
STEP = 256


def validate(prep, sources, signatures):
    if len(signatures) != len(CASES):
        raise ValueError("Supply each signed terminal receipt in seed then arm order")
    header = training.config(prep, sources)
    table = {}
    parameters = None
    by_seed = {}
    for name, pin in zip(CASES, signatures, strict=True):
        file = training.FITS / (name + ".json")
        if sha(file) != pin:
            raise ValueError("Terminal receipt changed")
        item = read(file)
        model = training.MODELS / (name + ".safetensors")
        assert training.tag(item["arm"], item["seed"]) == name and item["config"] == header
        assert sha(model) == item["weights"] and model.stat().st_size == item["bytes"]
        assert [x["step"] for x in item["log"]] == list(
            range(training.BLOCK, plan.STEPS + 1, training.BLOCK)
        )
        assert len(item["log"]) > 0 and item["observations"] == plan.STEPS * plan.BATCH
        assert not item["cost"]["swap"] and item["cost"]["allocated"] < 18 * 2**30
        if parameters is None:
            parameters = item["parameters"]
        assert parameters == item["parameters"]
        identity = (item["initial"], item["ids_views"], [x["draw"] for x in item["log"]])
        assert by_seed.setdefault(item["seed"], identity) == identity
        table[name] = dict(receipt=pin, weights=item["weights"], file_bytes=item["bytes"])
    assert len({x["weights"] for x in table.values()}) == len(CASES)
    assert len({x[0] for x in by_seed.values()}) == len(plan.SEEDS)
    return dict(
        producer=sha(Path(__file__)),
        preparation=prep,
        verification=sources,
        fits=table,
        parameters=parameters,
    )


def reference(panel):
    if panel not in data.PANELS:
        raise ValueError(panel)
    return "transfer" if panel in data.TEST else "calibration"


def centered(a):
    """Pearson cosine of fixed foreground-centered impressions."""
    x = a.reshape(len(a), -1).astype(np.float64)
    x -= x.mean(1, keepdims=True)
    lengths = np.linalg.norm(x, axis=1, keepdims=True)
    if not (lengths > 0).all():
        raise ValueError("Cannot center blank key")
    return (x / lengths).astype(np.float32)


def verify(z, n, width):
    if z.shape != (n, width) or z.dtype != np.float32 or not np.isfinite(z).all():
        raise ValueError("Invalid code vector")
    if np.max(np.abs(np.linalg.norm(z.astype(np.float64), axis=1) - 1)) > 2e-6:
        raise ValueError("Norm check failed")


@torch.inference_mode()
def embed(net, source, device):
    if net is None:
        return centered(source)
    x = torch.tensor(source, device=device, dtype=torch.float32) / 255.0
    return torch.cat([net(g) for g in x.split(STEP)]).cpu().numpy()


def blocks(a, b):
    """Full float64 products of the float32 codes in a reproducible order."""
    k = np.ascontiguousarray(b, np.float64)
    for start in range(0, len(a), STEP):
        q = np.ascontiguousarray(a[start : start + STEP], np.float64)
        yield start, np.einsum("ab,cb->ac", q, k, optimize=False)


def summarize(a, b):
    """No label access. Tie order is increasing reference position."""
    if len(b) < 2 or not len(a):
        raise ValueError("Empty enrollment or fewer than two keys")
    rows = []
    digest = sha256()
    for _, s in blocks(a, b):
        if not np.isfinite(s).all():
            raise ArithmeticError("Nonfinite cosine")
        digest.update(s.tobytes())
        j = np.arange(len(s))
        first = s.argmax(1)
        maximum = s[j, first]
        count = (s == maximum[:, None]).sum(1)
        s[j, first] = -np.inf
        nxt = s.argmax(1)
        rows.append(np.column_stack((first, maximum, nxt, s[j, nxt], count)))
    top = np.vstack(rows)
    return top, digest.hexdigest()


def arrays(prep):
    s = data.access(prep, NAMES)
    rows = {}
    for f in RASTERS:
        n = data.N if f == "transfer" else data.CAL if f == "calibration" else s["panels"][f]["kept"]
        x = np.fromfile(data.BANK / (f + ".u8"), np.uint8).reshape(n, 32, 32)
        assert (x.max(axis=(1, 2)) > 0).all()
        rows[f] = x
    return rows


def encode(method, weights, inputs, root, device):
    t = perf_counter()
    net = None
    if method != "raw":
        net = enc.load_encoder(
            training.MODELS / (method + ".safetensors"), weights["weights"], device=device
        )
    torch.cuda.synchronize()
    load = perf_counter() - t
    out = {}
    codes = {}
    for f, x in inputs.items():
        t = perf_counter()
        z = embed(net, x, device)
        elapsed = perf_counter() - t
        verify(z, len(x), enc.DIM if net is not None else data.AREA)
        codes[f] = z
        np.save(root / (method + "." + f + ".npy"), z, allow_pickle=False)
        out[f] = dict(n=len(x), rows_bytes=z.nbytes, encode_seconds=elapsed)
    for f in data.PANELS:
        bank = reference(f)
        t = perf_counter()
        table, pin = summarize(codes[f], codes[bank])
        duration = perf_counter() - t
        out[f].update(
            reference=bank,
            scores=pin,
            pairs=len(table) * len(codes[bank]),
            rank_seconds=duration,
            top_ties=int((table[:, 4] > 1).sum()),
        )
        np.save(root / (method + "." + f + ".top.npy"), table, allow_pickle=False)
    return dict(restore_seconds=load, panels=out)


def authenticate(pin):
    if not __debug__ or sha(FREEZE) != pin:
        raise ValueError("Supply the external score digest")
    f = read(FREEZE)
    b = f["binding"]
    expected = validate(b["preparation"], b["verification"], [b["fits"][k]["receipt"] for k in CASES])
    if b != expected or tuple(f["tables"]) != METHODS:
        raise ValueError("Incorrect training records")
    files = {
        method + "." + s + ".npy"
        for method in METHODS
        for s in (*RASTERS, *(q + ".top" for q in data.PANELS))
    }
    if set(f["files"]) != files or f["files"] != {path: sha(PATH / path) for path in files}:
        raise ValueError("All scores from all methods are required")
    return f


def main(prep, verified, *receipts):
    start = perf_counter()
    training.check_limit()
    if FREEZE.exists() or PATH.exists():
        raise FileExistsError(PATH)
    b = validate(prep, verified, receipts)
    images = arrays(prep)
    with training.job(0.72) as gpu, TemporaryDirectory(dir=data.HOME) as work:
        training.only_gpu(gpu)
        phase = training.energy(gpu.gpus)
        stage = Path(work) / "measurements"
        stage.mkdir()
        results = {}
        for name in METHODS:
            results[name] = encode(name, b["fits"].get(name), images, stage, gpu.device)
            print(
                name,
                "rows",
                sum(len(v) for v in images.values()),
                round(perf_counter() - start, 2),
                flush=True,
            )
        end = training.energy(gpu.gpus)
        files = {p.name: sha(p) for p in sorted(stage.iterdir())}
        assert validate(prep, verified, receipts) == b
        assert data.access(prep, NAMES)
        cost = training.resources(start)
        assert cost["wall_seconds"] < 5400 and cost["allocated"] < 18 * 2**30 and not cost["swap"]
        stage.rename(PATH)
        write(FREEZE, dict(binding=b, files=files, tables=results, cost=cost, energy_mJ=[phase, end]))
        print(sha(FREEZE), cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
