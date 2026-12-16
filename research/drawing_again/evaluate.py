"""Check actual rendered marks and preservation of an unrelated reading task."""

from __future__ import annotations
import sys
from io import BytesIO
from zipfile import ZipFile
from itertools import islice
from time import perf_counter
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import torch
from research.stream_legend import read, write, sha
from research.glyph_context import verify
from . import train as t

ARM = t.recall.ROUTES
NAMES = ("pretrain", "shared", *ARM)
prior = t.drawing
DEST = t.PRIVATE / "outcomes"
RESULT = t.PUBLIC / "result.json"
CODES = sorted(set([*prior.CODE, *verify.FILES, *t.emit.CODE, "research/drawing_again/evaluate.py"]))
VERIFICATION = "9ec80768e42ec68c7842391d57354768a6eaca64be41aa6289ae5a8e4a05600d"
BOOTSTRAP = 603042
DRAWS = 10_000


def original(name):
    section = t.require(prior.OUTPUT, t.DRAW)["methods"][name]
    folder = prior.DEST / name
    for path, checksum in section["files"].items():
        assert sha(folder / path) == checksum
    with np.load(folder / "decisions.npz", allow_pickle=False) as archive:
        row = dict(archive)
    assert prior.summarize(row, True) == section["scores"]
    return row


def bootstrap(records, draws=DRAWS):
    """Stratified windows, with the denominator recomputed for every draw."""
    if tuple(records) != NAMES:
        raise ValueError("Missing reader")
    first = records["pretrain"]
    for other in records.values():
        if not all(np.array_equal(first[k], other[k]) for k in prior.ADDRESSES):
            raise ValueError("Unpaired addresses")
    groups = first["collection"]
    n = len(groups)
    ids = [np.flatnonzero(groups == j) for j in np.unique(groups)]
    order = np.concatenate(ids)
    assert len(order) == n and np.array_equal(np.sort(order), np.arange(n))
    rng = np.random.default_rng(BOOTSTRAP)
    # One shared resampling matrix for all paired comparisons.
    reps = np.hstack([rng.choice(j, size=(draws, len(j))).astype(np.int32) for j in ids])
    assert reps.shape == (draws, n)
    spans = np.arange(first["target"].shape[1])[None, :] < prior.SPLIT
    masks = {"all": first["valid"], "ideographs": first["valid"] & prior.prior.cjk(first["target"])}
    entries = {}
    for scope, mask in masks.items():
        for field, section in [("hidden", spans), ("visible", ~spans)]:
            valid = mask & section
            h = {k: valid & (d["target"] == d["network"]) for k, d in records.items()}
            ns = valid.sum(1)
            denom = ns[reps].sum(1)
            assert np.all(denom > 0)
            contrasts = {}
            for k in ARM:
                for pivot in ("pretrain", "shared", "canvas"):
                    if k == pivot:
                        continue
                    delta = h[k].sum(1) - h[pivot].sum(1)
                    diff = delta[reps].sum(1) / denom
                    gain = int((h[k] & ~h[pivot]).sum())
                    lost = int((~h[k] & h[pivot]).sum())
                    assert gain - lost == delta.sum()
                    contrasts[k + "-" + pivot] = dict(
                        gains=gain,
                        losses=lost,
                        delta=float(delta.sum() / ns.sum()),
                        ci=np.quantile(diff, [0.025, 0.975]).tolist(),
                    )
            entries[scope + "/" + field] = dict(
                n=int(ns.sum()), success={k: int(x.sum()) for k, x in h.items()}, paired=contrasts
            )
    return entries


def decide(all_results, restored):
    valid = {}
    panel = all_results["all/hidden"]["paired"]
    for name in ARM:
        valid[name] = restored[name]["retained"] and panel[name + "-shared"]["ci"][0] > 0
    higher = panel["recall-canvas"]["ci"][0] > 0
    if valid["canvas"] and not (valid["recall"] and higher):
        preferred = "canvas"
    elif valid["recall"]:
        preferred = "recall"
    else:
        preferred = "pretrain"
    return dict(eligible=valid, improvement_over_canvas=higher, preferred=preferred)


def prediction_replay(readers):
    """Run both actual reader objects in the registered physical batch order."""
    _, saved = verify.checked(t.EMIT, VERIFICATION)
    stream = t.emit.prior
    original = stream.requests()
    calls = {k: 0 for k in readers}
    same = {k: 0 for k in readers}
    with ZipFile(t.emit.DEST / "answers.zip") as archive:
        for i in range(0, 256, stream.BATCH):
            items = list(islice(original, stream.BATCH))
            ref = list(islice(saved, stream.BATCH))
            assert len(ref) == len(items) == stream.BATCH
            for row, (s, _, _) in zip(ref, items, strict=True):
                assert row == dict(**s, arms=row["arms"], scores=row["scores"])
            pairs = [(q, p) for _, q, p in items]
            for key, reader in readers.items():
                obs = stream.erase(reader.observe(pairs), ref)
                outputs = reader.choose(pairs, obs)
                with ZipFile(BytesIO(), "w") as probe:
                    seen = set()
                    for y, r, (_, doc) in zip(outputs, ref, pairs, strict=True):
                        answer = stream.base.emit_row(y, "shared", doc, probe, seen)
                        old = r["arms"]["shared"]
                        for field in ("left", "right", "sha256", "rgba", "edges", "stop"):
                            assert answer[field] == old[field]
                        assert archive.read(old["rgba"]) == probe.read(answer["rgba"])
                        calls[key] += 1
                        same[key] += int(answer == old)
    assert all(n == 256 for n in calls.values())
    return dict(answers=calls, with_probabilities=same, verified=VERIFICATION)


@torch.inference_mode()
def test(*seals):
    start = perf_counter()
    t.base.bounds(20, True)
    if RESULT.exists() or DEST.exists():
        raise FileExistsError("Keep the original comparison")
    paths = {k: sha(k) for k in CODES}
    pins = dict(zip(ARM, seals, strict=True))
    clean = t.sources()
    rows = {k: t.require(t.paths(k)[0], p) for k, p in pins.items()}
    for k, r in rows.items():
        assert r["bindings"] == clean and r["route"] == k and r["step"] == t.STEPS
        assert r["curriculum"] == rows["canvas"]["curriculum"]
        assert len(r["history"]) == 32 and r["history"][-1]["last"] == t.STEPS
    t.emit.prior.base.previous.fit.data.lens.numerical()
    with t.base.job(0.74) as run, TemporaryDirectory(dir=t.PRIVATE) as tmp:
        assert run.world == 1
        d = run.device
        wall = t.base.energy(run.gpus)
        source = t.base.restore("shared", t.PARENT, t.TRIAL, d)
        restored = {}
        for k, r in rows.items():
            rd = t.recall.restore(
                source, t.paths(k)[1], route=k, parent=source.fit, checksum=r["weights"]
            )
            assert t.invariant(rd.layer, source.layer) == r["fixed"] and rd.eye is source.eye
            assert t.base.io.signature(rd.layer) == r["final"]
            restored[k] = rd
        replay = prediction_replay(restored)
        print("answer check", replay, flush=True)
        bench = prior.windows(run)
        views = t.base.images.Images.load(d)
        keys, bank, statistics = prior.prior.palette(views)
        assert statistics == read(prior.prior.RECEIPT)["observer"]
        records = {k: original(k) for k in ("pretrain", "shared")}
        methods = {}
        for k, rd in restored.items():
            records[k], methods[k] = prior.replay(
                rd.layer,
                bench,
                views,
                keys,
                bank,
                Path(tmp) / k,
                d,
                records["shared"],
                records["pretrain"],
            )
            print(k, methods[k]["scores"]["hidden"]["correct"], flush=True)
        stats = bootstrap(records)
        for k, item in methods.items():
            for field in ("hidden", "visible"):
                score = stats["all/" + field]
                assert score["success"][k] == item["scores"][field]["correct"]
                assert score["n"] == item["scores"][field]["n"]
                for old, section in [("shared", "reference"), ("pretrain", "pretrain")]:
                    assert all(
                        score["paired"][k + "-" + old][u] == item[section][field][u]
                        for u in ("gains", "losses", "delta")
                    )
        decision = decide(stats, methods)
        print("decision", decision, flush=True)
        assert paths == {k: sha(k) for k in CODES}
        torch.cuda.synchronize()
        after = t.base.energy(run.gpus)
        Path(tmp).rename(DEST)
        write(
            RESULT,
            dict(
                code=paths,
                fits=pins,
                bindings=clean,
                reading=replay,
                methods=methods,
                comparisons=stats,
                decision=decision,
                draws=DRAWS,
                seed=BOOTSTRAP,
                before=wall,
                after=after,
                cost=t.limit(start),
            ),
        )
        print("terminal", sha(RESULT), flush=True)


if __name__ == "__main__":
    test(*sys.argv[1:])
