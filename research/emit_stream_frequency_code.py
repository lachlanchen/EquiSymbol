"""Freeze original ink, printed ink and all sufficient coordinates before scoring."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import sys
import numpy as np
import torch

from research import emit_stream_impressions as initial, train_stream_frequency_code as fit
from research.stream_legend import read, sha, write
from research.stream_runtime import job
from research.stream_foreign_features import resources
from research.train_stream_corpus import energy

source = fit.source
HERE = "research/emit_stream_frequency_code.py"
MODELS = ("dense", "compact", *fit.ARMS)
ARMS = ("raw", *MODELS)
DIR = source.DIR / "outputs"
OUT = source.PUB / "freeze.json"
CONTROL = {
    "dense": "e22aeca14ce6cb366d7d426d885432699af105dabdbcd355bb79d8c3341c2d41",
    "compact": "4cd3dbe5dcdcb933ccd65fbadb79c02b70983d0578d4898ed78123cc9efbd8ec",
}
FILES = (initial.ART, initial.NPZ, *(k + ".bin" for k in MODELS))


def bindings(pins):
    if not __debug__ or set(pins) != set(fit.ARMS):
        raise ValueError("Incomplete model set")
    signed = initial.bindings(CONTROL)
    assert signed["archive"] == source.CACHE
    preflight = set()
    weights = {}
    for k, h in pins.items():
        path, file = fit.paths(k)
        if not h or sha(file) != h:
            raise ValueError("Wrong new weight receipt")
        data = read(file)
        preflight.add(data["preflight"])
        assert data["weights"] == sha(path)
        weights[k] = data["weights"]
    assert len(preflight) == 1
    check = next(iter(preflight))
    fit.admitted(check, False)
    return dict(
        check=check, original=signed, roster=fit.FEED, code=sha(HERE), pins=pins, weights=weights
    )


def load(pins, device):
    models = {k: initial.training.restore(k, h, device)[0] for k, h in CONTROL.items()}
    models.update({k: fit.restore(k, h, device)[0] for k, h in pins.items()})
    return models


def scores(arm, model, x):
    if arm in CONTROL:
        return initial.law(arm, model, x)
    short = model.components(model.features_of(x)).float()
    return short, model.combine(short)


def choose(name, model, raw, tiles, folder):
    dev = tiles.device
    columns = {}
    top = []
    ncompiled = 0
    delta = 0.0
    with (folder / (name + ".bin")).open("xb") as f:
        for part in raw.split(initial.CHUNK):
            y = part.to(dev)
            components, logits = scores(name, model, y)
            assert torch.isfinite(logits).all() and torch.isfinite(components).all()
            peak, index = logits.max(1)
            ties = (logits == peak[:, None]).sum(1)
            logp = peak - torch.logsumexp(logits, 1)
            outputs = dict(address=index.int(), peak=peak, logp=logp, tie=ties.int())
            for k, v in outputs.items():
                columns.setdefault(k, []).append(v.cpu())
            if name in fit.ARMS:
                alternative = model.compiled(y)
                assert torch.isfinite(alternative).all()
                ncompiled += int((alternative.argmax(1) != index).sum())
                delta = max(delta, float((alternative - logits).abs().max()))
            top.append(tiles.index_select(0, index).cpu())
            f.write(components.cpu().numpy().astype("<f4", copy=False).tobytes())
    return (
        torch.cat(top),
        {k: torch.cat(v) for k, v in columns.items()},
        dict(width=components.size(1), max_abs=delta, disagree=ncompiled)
        if name in fit.ARMS
        else dict(width=components.size(1)),
    )


def clocks(models, raw, dev):
    """Time retrieval of all winning addresses without logging the whole distribution."""
    sample = raw[:2048].to(dev)

    # Synchronization at the edges makes these total panel times, not enqueue times.
    def call(model):
        return torch.cat([model(p).argmax(1) for p in sample.split(initial.CHUNK)])

    baseline = {k: call(m) for k, m in models.items()}
    initial.wall()
    rounds = []
    for i in range(10):
        record = {}
        for j in range(len(MODELS)):
            k = MODELS[(i + j * (1 if i < 5 else -1)) % len(MODELS)]
            begin = initial.wall()
            out = call(models[k])
            record[k] = initial.wall() - begin
            assert torch.equal(out, baseline[k])
        rounds.append(record)
    return dict(sites=len(sample), batch=initial.CHUNK, seconds=rounds)


@torch.inference_mode()
def generate(owner, folder, pins):
    dev = owner.device
    start = initial.wall()
    observed = initial.training.core.Images.load(dev)
    painter = initial.training.restore_painter(dev)
    tiles = initial.fetch_bank(dev).tiles
    models = load(pins, dev)
    panel = source.panel(fit.FEED)
    examples = []
    ids = []
    values = {}
    t0 = initial.wall()
    for i, x, holes in initial.keys(panel, observed):
        ids.append(i)
        for hide in [True, False]:
            examples.append(initial.produce(painter, x, holes, hide).cpu())
    assert len(ids) == len(set(ids)) == len(panel)
    t1 = initial.wall()
    feedback = {}
    grade = {}
    with ZipFile(folder / initial.ART, "x") as z:
        raw = initial.record(torch.cat(examples), "raw", ids, z)
        clock = clocks(models, raw, dev)
        for k in ARMS:
            begin = initial.wall()
            if k == "raw":
                pictures = raw
                fields = {}
            else:
                pictures, fields, grade[k] = choose(k, models[k], raw, tiles, folder)
                pictures = initial.record(pictures, k, ids, z)
            fields.update(initial.measurements(painter.names, pictures, dev))
            for key, v in fields.items():
                m = v.cpu().numpy()
                assert np.isfinite(m).all()
                values[k + "_" + key] = m.reshape((len(ids), 2, initial.SLOTS) + m.shape[1:])
            feedback[k] = initial.wall() - begin
            print(k, feedback[k], flush=True)
    np.savez(folder / initial.NPZ, ids=np.array(ids, dtype="<i4"), **values)
    return dict(
        rows=len(ids),
        stamps=len(raw),
        readout=grade,
        clock=clock,
        load=t0 - start,
        paint=t1 - t0,
        save_seconds=feedback,
    )


def files(folder):
    if sorted(p.name for p in folder.iterdir()) != sorted(FILES):
        raise ValueError("Expected full measurements")
    return {f: dict(sha256=sha(folder / f), bytes=(folder / f).stat().st_size) for f in FILES}


def authenticate(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Unverified predictions")
    d = read(OUT)
    assert d["bindings"] == bindings(d["bindings"]["pins"]) and files(DIR) == d["files"]
    return d


def main(*args):
    with job(0.73) as owner:
        assert owner.gpus == (0,)
        t = perf_counter()
        pins = dict(zip(fit.ARMS, args, strict=True))
        before = energy(owner.gpus)
        b = bindings(pins)
        if OUT.exists() or DIR.exists():
            raise FileExistsError("Preserve earlier predictions")
        with TemporaryDirectory(dir=source.DIR) as tmp:
            dest = Path(tmp) / "outputs"
            dest.mkdir()
            result = generate(owner, dest, pins)
            assert bindings(pins) == b
            report = dict(
                bindings=b,
                output=result,
                files=files(dest),
                begin=before,
                end=energy(owner.gpus),
                cost=resources(t),
            )
            cost = report["cost"]
            assert (
                not cost["swap"] and cost["wall_seconds"] <= 1800 and cost["cgroup_peak"] <= 15 * 2**30
            )
            assert cost["allocated"] <= 18 * 2**30
            dest.rename(DIR)
            write(OUT, report)
        print(sha(OUT), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
