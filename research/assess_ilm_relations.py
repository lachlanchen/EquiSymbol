"""Count single and batched hits after authenticating every optical pass."""

from __future__ import annotations
import sys
from pathlib import Path
from time import perf_counter
from statistics import median
import numpy as np
from research import serve_ilm_relations as run
from research.stream_legend import read, sha, write

OUT = run.PUB / "result.json"
data = run.data


def receipt(pin):
    if not __debug__ or sha(run.FREEZE) != pin:
        raise ValueError("Need graph archive pin")
    j = read(run.FREEZE)
    b = j["bindings"]
    assert run.bind(b["audit"]) == b
    assert set(j["timings"]) == set(run.LAYOUT)
    assert all(v["min_cos"] >= 0.999 and v["reversed_min_cos"] >= 0.999 for v in j["sample"])
    assert len(j["files"]) == 16
    decisions = {}
    for p, (width, n) in run.LAYOUT.items():
        panel = j["timings"][p]
        assert (panel["n"], panel["batch"]) == (n, width)
        m = 27547 if p == "extended" else 20975
        assert panel["keys"] == m and len(panel["passes"]) == 8
        assert all(
            line == list(run.ORDER[i % 4 :] + run.ORDER[: i % 4])
            for i, line in enumerate(panel["passes"])
        )
        decisions[p] = {}
        for name in run.ORDER:
            r = panel["measurements"][name]
            assert (
                len(r["seconds"]) == 8 and median(r["seconds"]) == r["median"] and min(r["seconds"]) > 0
            )
            f = run.BASE / f"{p}_{name}.npy"
            assert sha(f) == j["files"][f.name]
            d = np.load(f, allow_pickle=False)
            assert d.shape == (n,) and d.dtype == np.int32 and (d >= 0).all() and (d < m).all()
            decisions[p][name] = d
    return j, decisions


def differences(d, ref, tie, y):
    change = d != ref
    hit = d == y
    return dict(
        correct=int(hit.sum()),
        match=float((~change).mean()),
        changed=int(change.sum()),
        won=int((change & hit).sum()),
        lost=int((change & (ref == y)).sum()),
        changed_from_tie=int((change & tie).sum()),
    )


def measurements(d, refs, ties, y):
    assert all(len(x) == len(y) for x in [*refs.values(), *ties.values(), *d.values()])
    return dict(
        n=len(y),
        qwen=int((d["qwen"] == y).sum()),
        **{
            k: differences(d[k], refs[b], ties[b], y)
            for k, b in (("detached", "detached"), ("native", "native"), ("half", "native"))
        },
    )


def report(f, z):
    data.validate(f["bindings"]["preparation"], labels=True)
    truth = read(data.BANK / data.LABEL)
    reference = {}
    ties = {}
    times = {}
    panels = {}
    faces = {}
    for name in ("detached", "native"):
        with np.load(run.emit.ROOT / ("604223-" + name + ".npz"), allow_pickle=False) as archive:
            reference[name] = {p: archive["rank_" + p][:, 0] for p in data.PANELS}
            ties[name] = {
                p: archive["score_" + p][:, 0] == archive["score_" + p][:, 1] for p in data.PANELS
            }
    for p, by_path in z.items():
        panel = f["timings"][p]
        secs = {name: x["median"] for name, x in panel["measurements"].items()}
        n = panel["n"]
        rows = [q for q in data.PANELS if data.gallery(q) == ("extended" if p == "extended" else "base")]

        def pack(d):
            return {k: np.concatenate([v[q] for q in rows])[:n] for k, v in d.items()}

        y = np.concatenate([truth[h] for h in rows])[:n]
        refs = pack(reference)
        ties_on = pack(ties)
        seconds = {
            k: dict(median=v, rate=n / v, vs_qwen=secs["qwen"] / v, vs_detached=secs["detached"] / v)
            for k, v in secs.items()
        }
        times[p] = seconds
        panels[p] = measurements(by_path, refs, ties_on, y)
        if p in ("extended", "base"):
            i = 0
            for h in rows:
                j = i + len(truth[h])

                def cut(bank):
                    return {k: v[i:j] for k, v in bank.items()}

                faces[h] = measurements(cut(by_path), cut(refs), cut(ties_on), y[i:j])
                i = j
            assert i == n
    pooled = dict(n=sum(r["n"] for r in faces.values()), qwen=sum(r["qwen"] for r in faces.values()))
    decisions = {}
    for name in ("detached", "native", "half"):
        pooled[name] = {
            k: sum(r[name][k] for r in faces.values()) for k in ("correct", "changed", "won", "lost")
        }
        if name == "detached":
            continue
        faithful = all(v[name]["match"] >= 0.999 for v in [*faces.values(), *panels.values()])
        better = pooled[name]["correct"] > pooled["qwen"]
        decisions[name] = dict(
            faithful=faithful,
            higher_pooled=better,
            hundred={k: faithful and better and v[name]["vs_qwen"] >= 100 for k, v in times.items()},
        )
    return dict(panels=panels, faces=faces, pooled=pooled, times=times, decision=decisions)


def main(pin):
    t = perf_counter()
    root = data.data.cpu()
    if OUT.exists():
        raise FileExistsError(OUT)
    results = report(*receipt(pin))
    cost = data.data.receipt(root, t)
    assert not cost["swap_bytes"] and cost["seconds"] < 2700
    write(OUT, dict(freeze=pin, code=sha(Path(__file__)), **results, cost=cost))
    print(sha(OUT), results["pooled"], results["decision"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
