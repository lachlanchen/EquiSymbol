"""Reconstruct every predicted surface. Keep gap sampling and tail sampling separate."""

from __future__ import annotations
from math import log
from time import perf_counter
from zipfile import ZipFile
import sys
import numpy as np

from radial.stream_picture_check import unpack
from research import grade_stream_frequency_code as prior
from research import emit_stream_tail as run
from research.stream_legend import read, write, sha
from research.stream_exam_kit import save_rows
from research.emit_stream_inline import cpu, receipt

plan = run.plan
trial = prior.trial
source = trial.source
base = prior.base
OUT = plan.PUB / "result.json"
CODE = "research/grade_stream_tail.py"


def pictures(folder, records, bank):
    ids = np.asarray([r["index"] for r, t in records])
    with np.load(folder / trial.initial.NPZ, allow_pickle=False) as a:
        data = {k: a[k] for k in a.files}
    assert np.array_equal(data["ids"], ids)
    result = {}
    with ZipFile(folder / trial.initial.ART) as z:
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


def verify(folder, raw, record, ref, roster):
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
        with (folder / (k + ".bin")).open("rb") as f:
            for begin in range(0, n, 128):
                end = min(begin + 128, n)
                ix = np.arange(end - begin)
                s = np.fromfile(f, dtype="<f4", count=len(ix) * width).reshape(len(ix), width)
                z = s if k == "dense" else prior.expand(s, addr, small)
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


def summarize(mode, panel, stored, meta):
    folder = run.DIR / mode
    roster = source.signed(plan.FEED)
    ref = base.target(panel)
    ink, raw = pictures(folder, panel, ref["bank"])
    loss, audit = verify(folder, raw, stored, ref, roster)
    answers = base.variables(ref, ink, raw, loss)
    rank = ref["rank"]
    top = np.isin(rank, roster["assigned"]["frequent"])
    han = base.cjk(ref["codes"])
    masks = dict(
        all=np.ones_like(top),
        direct=top,
        outside=(~top) & (rank >= 0),
        ideograph=han,
        rare_ideograph=han & ~top & (rank >= 0),
        unsupported=rank < 0,
        single=ref["aliases"] == 1,
        multiple=ref["aliases"] > 1,
    )
    names = np.asarray([r["collection"] for r, s in panel])
    measures, groups, contrasts = prior.summarize(masks, names, answers)
    parameters = {}
    for k in trial.MODELS:
        path, receipt_path = source.base.location(k) if k in trial.CONTROL else trial.fit.paths(k)
        info = read(receipt_path)
        assert sha(path) == info["weights"]
        parameters[k] = info["training"]["parameters"]["total"]

    eligible = masks["outside"].sum(1)
    assert eligible.tolist() == [r["outside"][mode] for r in meta]
    checks = prior.decide(masks, contrasts, parameters)["checks"]
    checks["outside_spread"] = int((eligible > 0).sum()) >= 100
    by_language = {}
    for language in sorted(set(names)):
        zone = (names == language)[:, None]
        by_language[str(language)] = {
            k: {
                arm: base.counts({key: v[:, 0] for key, v in fields.items()}, mask & zone)
                for arm, fields in answers.items()
            }
            for k, mask in masks.items()
        }
        assert by_language[str(language)]["all"] == groups[str(language)]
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

    ledger = save_rows(plan.PUB / (mode + ".jsonl.gz"), outputs)
    compressed = {k + "_" + key: v for k, data in answers.items() for key, v in data.items()}
    signals = plan.DIR / (mode + ".npz")
    np.savez(signals, **masks, **compressed)
    return dict(
        ledger=ledger,
        signals=sha(signals),
        parameters=parameters,
        measured=measures,
        languages=by_language,
        paired=contrasts,
        checks=checks,
        audit=audit,
        outside_groups=int((eligible > 0).sum()),
    )


def decide(past, reports):
    a, b = reports["natural"], reports["targeted"]
    assert a["parameters"] == b["parameters"] == past["parameters"]
    assert set(a["checks"]) == set(b["checks"]) == set(past["decision"]["checks"]) | {"outside_spread"}
    checks = {}
    pressure = {"outside", "outside_spread", "rare_vs_dense"}
    for k, v in past["decision"]["checks"].items():
        if k != "outside":
            checks["previous/" + k] = v
    for k, v in a["checks"].items():
        checks[("targeted/" if k in pressure else "natural/") + k] = (
            b["checks"][k] if k in pressure else v
        )
    assert all(isinstance(v, bool) for v in checks.values())
    return dict(checks=checks, eligible=all(checks.values()))


def main(pin):
    t = perf_counter()
    cg = cpu()
    if OUT.exists() or any(
        (plan.PUB / (m + ".jsonl.gz")).exists() or (plan.DIR / (m + ".npz")).exists() for m in plan.SETS
    ):
        raise FileExistsError("Preserve all preceding decisions")
    code = {p: sha(p) for p in (CODE, prior.CODE, base.HERE)}
    runinfo = run.authenticated(pin)
    panels = plan.panel(runinfo["bindings"]["panel"], verify=True)
    meta = read(plan.OUT)["rows"]
    assert sha(prior.OUT) == plan.PREVIOUS
    past = read(prior.OUT)
    results = {k: summarize(k, panels[k], runinfo["observations"][k], meta) for k in plan.SETS}
    decision = decide(past, results)
    assert sha(run.OUT) == pin and code == {p: sha(p) for p in code}
    cost = receipt(cg, t)
    assert cost["seconds"] < 3600 and not cost["swap_bytes"]
    write(
        OUT,
        dict(
            freeze=pin,
            previous=plan.PREVIOUS,
            code=code,
            conditions=results,
            decision=decision,
            bootstrap=dict(draws=prior.DRAWS, seed=prior.SEED),
            cost=cost,
        ),
    )
    print(sha(OUT), decision, cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
