"""Capture all new images in one run, leaving earlier records intact. No grade joins here."""

from collections import Counter
from hashlib import sha256
import sys
from time import perf_counter
import torch

from equisymbol.lines import LineReader
from equisymbol.relations import alphabet
from equisymbol.library import Dictionary, library
from equisymbol.optics import press
from research.line_eye import run
from research.line_context import fits, train, screens as data
from research.line_context.typed import BROWSER
from research.stream_foreign_features import resources
from research.train_stream_corpus import energy
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write
from research.stream_runtime import job

MATERIAL = "5f604cdd87750c0a957e97eb3d8794209454c1de3c5519ecef6e7d2f002cf309"
EARLIER = "b4855c5aa204f88ee057d295d29a869e33081d833e86e9f2ed20679aacac68ce"
NOTE = data.PUBLIC / "freeze.json"
CONTROLS = ("predict", "flat")
METHODS = (*train.ARMS, *CONTROLS)
PRIOR_COUNTS = dict(earlier=2048, browser=2048, paragraph=624)
MORE = "second"
COUNT = 6768
MODULES = (
    *run.MODULES,
    "research/line_context/collect.py",
    "research/line_context/fits.py",
    "research/line_context/typed.py",
)


def path(arm):
    if arm not in METHODS:
        raise ValueError("Unknown method")
    return data.LOCAL / (arm + ".jsonl.gz")


def expected(arm):
    return {**(PRIOR_COUNTS if arm not in CONTROLS else {}), MORE: 2048}


def weights(arm):
    return (run.train if arm in CONTROLS else fits).files(arm)[1]


def verify_fits(pins):
    if len(pins) != len(train.ARMS):
        raise ValueError("Supply repeat, print, context, rotate")
    result = {k: fits.verified(k, p) for k, p in zip(train.ARMS, pins, strict=True)}
    ref = result["repeat"]
    assert result["context"]["teacher"]["sha256"] == result["rotate"]["teacher"]["sha256"]
    for k, r in result.items():
        b = r["bindings"]
        assert b["paired"] == MATERIAL and b["browser"] == BROWSER and b["weights"] == train.WEIGHTS
        assert r["parameters"]["total"] == 247220 and r["initial"] == ref["initial"]
        assert len(r["history"]) == train.EPOCHS and r["cost"]["wall_seconds"] < 1800
        assert r["alternate_uses"] == (0 if k == "repeat" else train.N * 12)
        for a, other in zip(r["history"], ref["history"], strict=True):
            for f in ("epoch", "steps", "order", "rng", "learning_rate"):
                assert a[f] == other[f]
            assert all(a["stats"][j] == other["stats"][j] for j in ("positions", "hidden"))
            if k == "rotate":
                assert a["rotation"]["sites"] == r["teacher"]["sites"]
            else:
                assert a["rotation"] is None
    return result


def binding(pins):
    if not __debug__:
        raise ValueError("Validation required")
    ref = run.seal(EARLIER)
    result = verify_fits(pins)
    training = {
        k: dict(receipt=p, binary=result[k]["weights"]) for k, p in zip(train.ARMS, pins, strict=True)
    }
    training.update({k: ref["bindings"]["training"][k] for k in CONTROLS})
    assert training["predict"]["binary"] == train.WEIGHTS and sha(data.BROWSER) == BROWSER
    return dict(
        plan=train.PLAN,
        source=BROWSER,
        material=MATERIAL,
        earlier=EARLIER,
        code={f: sha(f) for f in MODULES},
        training=training,
    )


def roster(arm):
    if arm not in CONTROLS:
        yield from run.roster()
    for j, (case, png) in enumerate(data.impressions(BROWSER)):
        yield MORE, j, case["face"], case["png"], png


def stream(reader, eye, counters, arm):
    counts = Counter()
    for j, (c, i, face, key, png) in enumerate(roster(arm)):
        assert sha256(png).hexdigest() == key
        obs = run.measure(reader, eye, c, png)
        counts[c] += 1
        counters["all"] += 1
        counters[obs["status"]] += 1
        if obs["status"] == "ok":
            counters["regions"] += len(obs["letters"])
            counters["offered"] += sum(int(v[9]) for v in obs["letters"])
            counters["optical"] += sum(int(v[11] is not None and v[11][-1] > 0) for v in obs["letters"])
            for k in ("local", "secondary", "queries"):
                counters[k] += obs[k]
        yield dict(**run.signature(c, i, face, key), **obs)
        if (j + 1) % 256 == 0:
            print(arm, j + 1, counts, flush=True)
    assert counts == expected(arm)


def seal(pin):
    if not pin or sha(NOTE) != pin:
        raise ValueError("Expected authenticated terminal image records")
    m = read(NOTE)
    signed = m["bindings"]
    assert binding([signed["training"][k]["receipt"] for k in train.ARMS]) == signed
    assert set(m["methods"]) == set(METHODS)
    for k, d in m["methods"].items():
        assert d["stats"]["all"] == sum(expected(k).values()) and sha(path(k)) == d["sha"]
    return m


def records(m, k):
    if k in CONTROLS:
        previous = read(run.NOTE)
        assert sha(run.NOTE) == EARLIER
        yield from run.records(previous, k)
    yield from load_rows(path(k), m["methods"][k]["sha"])


def main(*pins):
    start = perf_counter()
    if NOTE.exists() or any(path(k).exists() for k in METHODS):
        raise FileExistsError("Preserve first outputs")
    binds = binding(pins)
    results = {}
    with job(0.7) as gpu, Dictionary(run.former.DIR) as library_data:
        assert gpu.world == 1
        before = energy(gpu.gpus)
        reader = library(library_data, device=gpu.device)
        canonical = press()
        assert canonical.fingerprint == run.train.REF
        symbols = alphabet(canonical, device=gpu.device)
        assert symbols.slots == tuple(range(train.net.ALPHABET - 1))
        start_read = perf_counter()
        print("ready", start_read - start, flush=True)
        for k in METHODS:
            t = perf_counter()
            eye = LineReader(
                weights(k),
                binds["training"][k]["binary"],
                device=gpu.device,
                reference=canonical,
                index=symbols,
            )
            collect = Counter()
            digest = save_rows(path(k), stream(reader, eye, collect, k))
            torch.cuda.synchronize()
            assert sha(path(k)) == digest and collect["all"] == sum(expected(k).values())
            results[k] = dict(stats=dict(collect), seconds=perf_counter() - t, sha=digest)
            print("complete", k, results[k], flush=True)
        after = energy(gpu.gpus)
        assert binding(pins) == binds
        cost = resources(start)
        assert cost["wall_seconds"] < 10800 and cost["allocated"] < 18 * (1 << 30) and cost["swap"] == 0
        write(
            NOTE,
            dict(
                bindings=binds,
                methods=results,
                board=[before, after],
                startup=start_read - start,
                cost=cost,
            ),
        )
    print("terminal", sha(NOTE), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
