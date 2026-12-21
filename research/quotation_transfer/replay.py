"""Independent recalculation of the short-reader transfer experiment."""

from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import sys
import numpy as np

from research.visible_answer import independent as ind
from research.visible_answer.recount import extract
from . import emit as e
from .train import OUT, HERE, WEIGHTS, c, original, press, start


def matrix(roster, truth):
    indexes = {}
    names = ("original", "prints", "predict")
    variants = ("original", "serif", "mono", "slanted", "mixed")
    for addr, chars, pred in roster:
        k = (addr["mode"], addr["group"])
        book = indexes.setdefault(k, {})
        ix = book.setdefault(addr["q"], {})
        assert addr["photo"] == ["plain", "second"][len(ix)]
        flags = np.zeros((6, 3), bool)
        if chars:
            grades = ind.grades(
                chars,
                k[1] == "science",
                truth[addr["q"]],
                {"%s/%s" % parts: interval for parts, interval in pred.items()},
            )
            flags[:5] = np.array(
                [[grades[f"{m}/{r}"] for r in names] for m in variants]
            )
            flags[5] = np.logical_and.reduce(flags[2:5], axis=0)
        ix[addr["photo"]] = flags
    for k, q in indexes.items():
        assert len(q) == 112
        a = np.array([list(o.values()) for o in q.values()])
        assert a.shape == (112, 2, 6, 3)
        yield k, a


def recount(results, mats):
    heads = ("original", "prints", "predict")
    n = 0
    variants = (*press.TEST, "all_new")
    for m in e.MODES:
        groups = e.GROUPS
        state = np.stack([mats[m, g] for g in groups])
        paired = state.all(2).astype(np.int8)
        assert paired.shape == (3, 112, 6, 3)
        for t in range(3):
            hits = (state[:, :, t] if t < 2 else paired).sum(1)
            for g, r in zip(groups, hits, strict=True):
                report = results["counts"][m][g][("plain", "second", "both")[t]][
                    "views"
                ]
                for k, hit in zip(variants, r, strict=True):
                    assert report[k] == dict(zip(heads, map(int, hit)))
        rng = np.random.Generator(np.random.PCG64(1200409))
        ids = rng.integers(112, size=(3, 10000, 112))
        samples = np.zeros(ids.shape, dtype=np.int32)
        for b in range(3):
            np.add.at(samples[b], (np.arange(10000)[:, None], ids[b]), 1)
        for i, j in ((1, 0), (2, 0), (2, 1)):
            delta = paired[:, :, :, i] - paired[:, :, :, j]
            res = samples @ delta
            for group in range(4):
                g = groups[group] if group < 3 else "balanced"
                if group == 3:
                    a = delta.reshape(-1, 6)
                    dist = res.sum(0) / 336
                else:
                    a = delta[group]
                    dist = res[group] / 112
                bounds = np.quantile(dist, (0.025, 0.975), axis=0)
                for t, k in enumerate(variants):
                    rec = results["paired"][m][k][heads[i] + "-" + heads[j]][g]
                    x = a[:, t]
                    assert (x == 1).sum() == rec["wins"] and (x < 0).sum() == rec[
                        "losses"
                    ]
                    np.testing.assert_allclose(
                        rec["ci"], bounds[:, t], atol=3e-16, rtol=0
                    )
                    assert rec["delta"] == x.mean()
                    n += 1
    return n


def audit(pin):
    tick = start()
    results = c.read(OUT / "result.json", pin)
    c.verify(results["bindings"])
    emit = c.read(OUT / "freeze.json", results["freeze"])
    c.verify(emit["bindings"])
    train = c.read(OUT / "fit.json", emit["fit"])
    c.verify(train["bindings"])
    paths = {
        "original": original.WEIGHTS,
        "prints": WEIGHTS / "prints",
        "predict": WEIGHTS / "predict",
    }
    rows = c.consume(e.DEST / e.FILES[0], emit["files"][e.FILES[0]])
    weights = {}
    for k, path in paths.items():
        receipt = c.read(
            path / "fit.json",
            train["control"] if k == "original" else train["states"][k],
        )
        name = "visual.safetensors"
        weights[k] = ind.Weights(c.check(path / name, receipt["files"][name]))
    bindings = c.pins(
        [
            OUT / "result.json",
            OUT / "freeze.json",
            HERE / "replay.py",
            Path("research/visible_answer/recount.py"),
            Path("research/visible_answer/independent.py"),
        ]
    )
    records = []
    stats = {k: Counter() for k in paths}
    with ZipFile(c.check(e.DEST / e.FILES[1], emit["files"][e.FILES[1]])) as stream:
        for i, case in enumerate(rows):
            native = extract(stream, case["packet"])
            loc = {}
            for v, part in case["views"].items():
                reply = extract(stream, part["input"])
                assert len(native.ink) == len(reply.ink)
                for method, w in weights.items():
                    just = part["readers"][method]
                    segment = extract(stream, just["packet"])
                    s = just["start"]
                    t = just["stop"]
                    place = (s, t) if len(reply.ink) else None
                    assert reply.ink.cells[s:t] == segment.ink.cells
                    check = stats[method]
                    check["calls"] += 1
                    if place is not None:
                        pair, mass = ind.exhaustive(w(reply.ink))
                        check["max_mass_error"] = max(
                            check["max_mass_error"], abs(mass - just["mass"])
                        )
                        check["different64"] += int(place != pair)
                        check["intervals"] += len(reply.ink) * (len(reply.ink) + 1) // 2
                    loc[v, method] = place
            records.append(
                (case, "".join(native.characters) if case["complete"] else None, loc)
            )
            if i % 200 == 0:
                print(i, flush=True)
    assert len(records) == 1344
    inputs = c.read(OUT / "inputs.json", train["inputs"])
    raw = c.read(
        c.BASE / "visible-answer/answers.json", inputs["visible-answer/answers.json"]
    )
    control = c.read(c.BASE / "print-reading/selection.json", raw["panels"])
    truth = {
        v["id"]: v["answer"]
        for v in c.consume(
            c.HOME / "print-reading/test.keys.jsonl.gz", control["keys"]["test"]
        )
    }
    comparisons = recount(results, dict(matrix(records, truth)))
    assert comparisons == 144
    c.verify(bindings)
    print(
        c.save(
            OUT / "recount.json",
            dict(
                result=pin,
                bindings=bindings,
                models=stats,
                verified=len(records),
                paired=comparisons,
                cost=c.cost(tick),
            ),
        )
    )


if __name__ == "__main__":
    audit(*sys.argv[1:])
