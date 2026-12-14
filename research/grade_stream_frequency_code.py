"""Reconstruct all shared and unshared scores, and count literal image hits."""

from __future__ import annotations

from hashlib import sha256
from math import log
from time import perf_counter
import sys
from zipfile import ZipFile
import torch
import numpy as np

from radial.stream_picture_check import pack, unpack
from research import grade_stream_impressions as base, emit_stream_frequency_code as trial
from research.stream_legend import read, write, sha
from research.stream_exam_kit import save_rows
from research.emit_stream_inline import cpu, receipt

source = trial.source
OUT = source.PUB / "result.json"
SCORES = source.DIR / "scores.npz"
LEDGER = source.PUB / "paragraphs.jsonl.gz"
EXAMPLES = source.PUB / "pictures"
SEED = 8123315
DRAWS = 10_000
CODE = "research/grade_stream_frequency_code.py"


def pictures(records, bank):
    ids = np.asarray([r["index"] for r, t in records])
    with np.load(trial.DIR / trial.initial.NPZ, allow_pickle=False) as a:
        data = {k: a[k] for k in a.files}
    assert np.array_equal(data["ids"], ids)
    result = {}
    with ZipFile(trial.DIR / trial.initial.ART) as z:
        files = {f"{a}/{i}.png" for a in trial.ARMS for i in ids}
        assert len(files) == len(z.namelist()) and set(z.namelist()) == files
        for k in trial.ARMS:
            v = np.stack([unpack(z.read(f"{k}/{n}.png")).numpy() for n in ids])
            assert v.shape == (len(ids), 2, 16, 256)
            if k != "raw":
                ix = data[k + "_address"]
                assert ix.min() >= 0 and ix.max() < base.SIZE and np.array_equal(v, bank[ix])
            result[k] = v
    return result, data


def expand(data, addresses, coords):
    width = 4 * base.CODE
    if data.ndim != 2 or data.shape[1] != width + len(addresses):
        raise ValueError("Inconsistent coordinate projection")
    out = base.add_scores(data[:, :width], coords, [base.CODE] * 4)
    if len(addresses):
        out[:, addresses] = data[:, width:]
    return out


def verify(raw, record, ref, roster):
    small = base.coordinates(base.SIZE, base.CODE)
    target = np.broadcast_to(ref["rank"][:, None, :], raw["dense_address"].shape).ravel()
    n = target.size
    assert n == record["output"]["stamps"]
    losses = {}
    audits = {}
    for k in trial.MODELS:
        addr = roster["assigned"].get(k, [])
        width = base.SIZE if k == "dense" else base.CODE * 4 + len(addr)
        assert width == record["output"]["readout"][k]["width"]
        delta = 0.0
        truth = []
        with (trial.DIR / (k + ".bin")).open("rb") as f:
            for begin in range(0, n, 128):
                end = min(begin + 128, n)
                ix = np.arange(end - begin)
                s = np.fromfile(f, dtype="<f4", count=len(ix) * width).reshape(len(ix), width)
                z = s if k == "dense" else expand(s, addr, small)
                assert np.isfinite(z).all()
                ids = z.argmax(1)
                peak = z[ix, ids]
                assert np.array_equal(ids, raw[k + "_address"].ravel()[begin:end])
                assert np.array_equal(peak, raw[k + "_peak"].ravel()[begin:end])
                assert np.array_equal((z == peak[:, None]).sum(1), raw[k + "_tie"].ravel()[begin:end])
                v = z.astype(np.float64) - peak[:, None]
                answer = target[begin:end]
                logp = -np.log(np.exp(v).sum(1))
                delta = max(delta, float(np.max(np.abs(logp - raw[k + "_logp"].ravel()[begin:end]))))
                truth.append(np.where(answer >= 0, -(v[ix, answer] + logp) / log(2), np.inf))
            assert not f.read(1)
        assert delta < 1e-4
        losses[k] = np.concatenate(truth).reshape(raw[k + "_address"].shape)
        audits[k] = dict(rows=n, maximum_logp_error=delta, non_unique=int((raw[k + "_tie"] > 1).sum()))
        print(k, audits[k], flush=True)
    return losses, audits


def sample(names):
    rng = np.random.Generator(np.random.PCG64(SEED))
    b = np.zeros((DRAWS, len(names)), dtype=np.uint16)
    for k in sorted(set(names)):
        ids = np.flatnonzero(names == k)
        v = rng.choice(ids, (DRAWS, len(ids)))
        np.add.at(b, (np.arange(DRAWS)[:, None], v), 1)
    assert (b.sum(1) == len(names)).all()
    return b.astype(np.float64)


def summarize(masks, names, answers):
    def measures(mask, j):
        return {
            k: base.counts({key: v[:, j] for key, v in fields.items()}, mask)
            for k, fields in answers.items()
        }

    out = {
        view: {k: measures(m, j) for k, m in masks.items()} for j, view in enumerate(trial.initial.VIEWS)
    }
    groups = {str(k): measures(masks["all"] & (names == k)[:, None], 0) for k in sorted(set(names))}
    b = sample(names)
    contrasts = {}
    for a in ("frequent", "random", "shared"):
        for d in answers:
            if a == d:
                continue
            pair = {}
            for target in ("image", "name"):
                fields = [answers[k][target][:, 0] for k in (a, d)]
                for k in ("all", "ideograph", "direct", "outside", "rare_ideograph"):
                    pair[target + "_" + k] = base.contrast(b, masks[k], *fields)
            contrasts[a + "-" + d] = pair
    return out, groups, contrasts


def decide(masks, contrasts, parameters):
    def clears(k, metric, bound):
        d = contrasts["frequent-" + k][metric]
        return bool(d["ci95"] is not None and d["undefined"] == 0 and d["ci95"][0] > bound)

    checks = dict(
        paragraphs=len(masks["all"]) >= 256,
        ideographs=int(masks["ideograph"].sum()) >= 1024,
        source_spread=int(masks["ideograph"].any(1).sum()) >= 64,
        outside=int(masks["outside"].sum()) >= 1024,
        tenfold=parameters["dense"] >= 10 * parameters["frequent"],
        matched=parameters["random"] == parameters["frequent"],
        vs_dense=clears("dense", "image_all", -0.01),
        ideograph_vs_dense=clears("dense", "image_ideograph", -0.02),
        names=clears("raw", "name_all", -0.02),
        vs_random=clears("random", "image_ideograph", 0),
        vs_shared=clears("shared", "image_ideograph", 0),
        rare_vs_dense=clears("dense", "image_outside", -0.02),
    )
    return dict(checks=checks, all_pass=all(checks.values()))


def examples(panel, images, results):
    cases = {}
    ours = results["frequent"]["image"][:, 0]
    for k in ("dense", "shared", "random"):
        parent = results[k]["image"][:, 0]
        for name, mask in (("gain", ours & ~parent), ("loss", parent & ~ours)):
            key = k + "_" + name
            where = np.argwhere(mask)
            cases[key] = None
            if not len(where):
                continue
            i, j = map(int, where[0])
            actual = {}
            for label, v in images.items():
                stamp = v[i, 0, j].copy()
                b = pack(torch.from_numpy(stamp).reshape(1, 1, 256))
                d = sha256(b).hexdigest()
                path = EXAMPLES / (d + ".png")
                path.parent.mkdir(exist_ok=True, parents=True)
                if not path.exists():
                    path.write_bytes(b)
                assert sha(path) == d and np.array_equal(unpack(b).numpy()[0, 0], stamp)
                actual[label] = dict(
                    png=d,
                    image=bool(results[label]["image"][i, 0, j]),
                    name=bool(results[label]["name"][i, 0, j]),
                )
            cases[key] = dict(index=panel[i][0]["index"], hole=j, arms=actual)
    return cases


def main(pin):
    start = perf_counter()
    cg = cpu()
    if not __debug__ or any(x.exists() for x in (OUT, SCORES, LEDGER)):
        raise ValueError("Preserve earlier results")
    run = trial.authenticate(pin)
    roster = source.signed(trial.fit.FEED)
    panel = source.panel(trial.fit.FEED)
    ref = base.target(panel)
    ink, raw = pictures(panel, ref["bank"])
    loss, audit = verify(raw, run, ref, roster)
    answers = base.variables(ref, ink, raw, loss)
    rank = ref["rank"]
    top = np.isin(rank, roster["assigned"]["frequent"])
    han = base.cjk(ref["codes"])
    masks = dict(
        all=np.ones_like(top),
        direct=top,
        outside=~top,
        ideograph=han,
        rare_ideograph=han & ~top,
        unsupported=rank < 0,
        single=ref["aliases"] == 1,
        multiple=ref["aliases"] > 1,
    )
    names = np.asarray([r["collection"] for r, s in panel])
    measures, groups, contrasts = summarize(masks, names, answers)
    parameters = {}
    for k in trial.MODELS:
        path, receipt_path = source.base.location(k) if k in trial.CONTROL else trial.fit.paths(k)
        info = read(receipt_path)
        assert sha(path) == info["weights"]
        parameters[k] = info["training"]["parameters"]["total"]
    decision = decide(masks, contrasts, parameters)
    example = examples(panel, ink, answers)
    outputs = []
    for i, (r, s) in enumerate(panel):
        item = {
            k: {
                view: {metric: int(v[i, j].sum()) for metric, v in d.items() if v.dtype == bool}
                for j, view in enumerate(trial.initial.VIEWS)
            }
            for k, d in answers.items()
        }
        outputs.append(
            dict(
                index=r["index"],
                collection=r["collection"],
                sizes={k: int(m[i].sum()) for k, m in masks.items()},
                scores=item,
            )
        )
    evidence = {k + "_" + metric: v for k, data in answers.items() for metric, v in data.items()}
    evidence.update(masks)
    np.savez(SCORES, **evidence)
    ledger = save_rows(LEDGER, outputs)
    usage = receipt(cg, start)
    assert usage["seconds"] < 2700 and usage["swap_bytes"] == 0
    result = dict(
        freeze=pin,
        code={p: sha(p) for p in (CODE, base.HERE)},
        signals=sha(SCORES),
        ledger=ledger,
        measured=measures,
        collections=groups,
        parameters=parameters,
        examples=example,
        decision=decision,
        audit=audit,
        bootstrap=dict(seed=SEED, draws=DRAWS),
        paired=contrasts,
        cost=usage,
    )
    write(OUT, result)
    print(sha(OUT), decision, usage, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
