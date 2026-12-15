"""Joint source-only transfer of every terminal optical model."""

from __future__ import annotations
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys
import numpy as np
import torch
from research import train_ilm_relations as fit, prepare_ilm_relations as data
from research.stream_legend import read, sha, write

OUT = data.PUBLIC / "freeze.json"
ROOT = data.LOCAL / "estimates"
ARMS = fit.relations.ARMS
SEEDS = fit.course.SEEDS
AGENDA = tuple((s, a) for i, s in enumerate(SEEDS) for a in ARMS[i:] + ARMS[:i])
ORDER = tuple(f"{s}-{a}" for s in SEEDS for a in ("detached", *ARMS))


def history(log):
    return [(x["step"], x["lr"], x["draw"]) for x in log]


def auth(prep, teacher, *pins):
    f = data.validate(prep)
    config = fit.config(teacher)
    assert config["controls"]["preparation"] == f["bindings"]["original"]
    teachers = read(fit.source.TABLE)["bindings"]["teachers"]
    checks = {}
    parents = {}
    starts = {}
    for seed in SEEDS:
        k = fit.parent.tag("detached", seed)
        parents[seed] = read(fit.parent.FITS / (k + ".json"))
        checks[k] = teachers[k]["receipt"]
    for (seed, arm), pin in zip(AGENDA, pins, strict=True):
        record, model = fit.paths(arm, seed)
        assert sha(record) == pin
        v = read(record)
        assert v["seed"] == seed and v["arm"] == arm and v["config"] == config
        assert v["weights"] == sha(model) and v["bytes"] == model.stat().st_size
        assert v["initial"] == starts.setdefault(seed, v["initial"])
        assert v["ids_views"] == parents[seed]["ids_views"]
        assert len(v["log"]) == 24 and history(v["log"]) == history(parents[seed]["log"])
        assert v["observations"] == 12288 * 256 and v["unfolded"]["parameters"] == 124480
        assert v["cost"]["allocated"] < 18 * 2**30 and not v["cost"]["swap"]
        checks[fit.tag(arm, seed)] = pin
    assert set(checks) == set(ORDER) and len(set(starts.values())) == 3
    return dict(
        plan=data.SIGN, preparation=prep, teachers=teacher, fits=checks, code=sha(Path(__file__))
    )


def restore(k, *, fold=False):
    original = k.endswith("-detached")
    owner = fit.parent if original else fit
    path = owner.MODELS / (k + ".safetensors")
    pin = read(owner.FITS / (k + ".json"))["weights"]
    return (
        fit.source.metric.load_encoder(path, pin)
        if original
        else fit.miniature.load_encoder(path, pin, fold=fold)
    )


@torch.no_grad()
def encode(net, source):
    z = torch.cat([net(block.float() / 255.0) for block in torch.from_numpy(source).split(256)])
    assert z.isfinite().all() and (z.norm(dim=1) - 1).abs().max() < 1e-5
    return z.numpy()


def rank(keys, queries):
    key = keys.astype("f8").T
    places = np.empty((len(queries), 5), "i4")
    value = np.empty_like(places, "f4")
    for p in range(0, len(queries), 128):
        q = queries[p : p + 128].astype("f8")
        matrix = (q @ key).astype("f4")
        ix = np.arange(len(q))
        for j in range(5):
            at = matrix.argmax(axis=1)
            places[p : p + len(q), j] = at
            value[p : p + len(q), j] = matrix[ix, at]
            matrix[ix, at] = -np.inf
    return places, value


def run(k, tables, path):
    t = perf_counter()
    net = restore(k)
    elapsed = {"restore": perf_counter() - t}
    vectors = {}
    scores = {}
    for name, table in tables.items():
        t = perf_counter()
        vectors[name] = encode(net, table)
        elapsed["encode_" + name] = perf_counter() - t
    keys = dict(base=vectors["base"], extended=np.vstack([vectors["base"], vectors["extra"]]))
    for face in data.PANELS:
        t = perf_counter()
        pos, val = rank(keys[data.gallery(face)], vectors[face])
        elapsed["search_" + face] = perf_counter() - t
        scores["rank_" + face] = pos
        scores["score_" + face] = val
    np.savez(path, **vectors, **scores)
    return dict(
        sha=sha(path),
        seconds=elapsed,
        index={y: z.nbytes for y, z in keys.items()},
        model=fit.counts(net),
    )


def validate(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("expected freeze")
    j = read(OUT)
    b = j["bindings"]
    assert b == auth(b["preparation"], b["teachers"], *(b["fits"][f"{s}-{a}"] for s, a in AGENDA))
    assert set(j["models"]) == set(ORDER)
    for k, m in j["models"].items():
        assert m["sha"] == sha(ROOT / (k + ".npz"))
    return j


def main(*pins):
    t = perf_counter()
    root = data.data.cpu()
    if OUT.exists() or ROOT.exists():
        raise FileExistsError(ROOT)
    b = auth(*pins)
    _, tables = data.images(pins[0])
    records = {}
    with TemporaryDirectory(dir=data.LOCAL) as temp:
        folder = Path(temp) / "results"
        folder.mkdir()
        for k in ORDER:
            records[k] = run(k, tables, folder / (k + ".npz"))
            print(k, records[k]["sha"], round(perf_counter() - t, 3), flush=True)
        assert auth(*pins) == b
        cost = data.data.receipt(root, t)
        assert cost["seconds"] < 2700 and not cost["swap_bytes"]
        folder.rename(ROOT)
        write(OUT, dict(bindings=b, models=records, cost=cost))
    print(sha(OUT), cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
