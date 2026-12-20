"""Close both smaller readers before joining the original score panel."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from zipfile import ZipFile

from safetensors.torch import load_file

from equisymbol.visual_dialogue import network as n
from research.visual_dialogue import (
    common as c,
    capture,
    device,
    prepare,
    responses as r,
)
from . import forecast as f, fit

CODE = fit.R / "emit.py"


def paired(small, forecast):
    models = {
        arm: fit.verify(arm, pin)
        for arm, pin in zip(f.ARMS, (small, forecast), strict=True)
    }
    a, b = models.values()
    for k in (
        "initial",
        "rank",
        "order",
        "serving_parameters",
        "bindings",
        "counts",
        "teacher",
    ):
        if a[k] != b[k]:
            raise ValueError("Readers differ outside the treatment")
    assert (
        a["terminal"] != b["terminal"]
        and a["coefficient"] == 0
        and b["coefficient"] == f.WEIGHT
    )
    bindings = {
        **a["bindings"],
        str(fit.E / "small.json"): small,
        str(fit.E / "forecast.json"): forecast,
        **c.pins((CODE, *capture.CODE)),
    }
    return bindings, models


def activate(trunk, arm, models):
    if arm in c.ARMS:
        return capture.activate(trunk, arm, models)
    state = c.check(fit.files(arm)[0], models[arm]["weights"])
    net = n.Update(trunk, rank=f.RANK)
    net.load_state_dict(load_file(state), strict=True)
    return net.requires_grad_(False).eval().to(trunk.device)


def match(small, forecast, original):
    bindings, models = paired(small, forecast)
    old = c.closed("freeze.json", original)
    planes = old["planes"]
    info = c.closed("planes-panel.json", planes)
    training = c.closed("planes-fit.json", bindings[str(c.E / "planes-fit.json")])
    meta = c.closed("training.json", training["receipt"])
    assert old["panel"] == meta["bindings"][str(c.E / "panel.json")] == info["receipt"]
    bindings.update(
        {
            **info["bindings"],
            str(c.E / "planes-panel.json"): planes,
            str(c.E / "freeze.json"): original,
        }
    )
    c.verify(bindings)
    return bindings, models, planes, c.roster(old["panel"])


def emit(arm, small, forecast, original):
    clock = c.start()
    if arm not in f.ARMS:
        raise ValueError(arm)
    path = fit.fresh("replies/" + arm)
    root = fit.W / "replies"
    root.mkdir(exist_ok=True, parents=True)
    dest = root / arm
    if dest.exists():
        raise FileExistsError(dest)
    bindings, models, planes, roster = match(small, forecast, original)
    gpu = {}
    with prepare.Planes("panel", planes) as cache, TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp) / arm
        folder.mkdir()
        with device.open_reader(gpu) as trunk:
            update = activate(trunk, arm, models)
            info = capture.generate(trunk, update, cache, roster, folder)
        assert gpu["base"] == models[arm]["gpu"]["base"]
        c.verify(bindings)
        folder.rename(dest)
    info.update(
        arm=arm,
        bindings=bindings,
        gpu=gpu,
        delta=models[arm]["weights"],
        cost=c.cost(clock),
    )
    print("written", c.save(path, info), flush=True)


def verified(arm, pin):
    meta = fit.load("replies/" + arm, pin)
    folder = fit.W / "replies" / arm
    if set(meta["files"]) != set(capture.FILES) or meta["arm"] != arm:
        raise ValueError("Missing packets")
    for name, h in meta["files"].items():
        c.check(folder / name, h)
    a, b, p = capture.FILES
    rows = list(c.consume(folder / a, meta["files"][a]))
    times = list(c.consume(folder / b, meta["files"][b]))
    assert meta["throughput"] == capture.summarize(times)
    return meta, rows, times, folder / p


def replay(arm, pin, cache, roster, model, bindings):
    meta, rows, times, p = verified(arm, pin)
    assert meta["bindings"] == bindings and meta["delta"] == model["weights"]
    groups = r.plan(cache.turns)
    assert meta["order"] == r.order(groups) and meta["batches"] == len(groups)
    counts = Counter()
    seen = set()
    k = 0
    with ZipFile(p) as z:
        for j, (group, timing) in enumerate(zip(groups, times, strict=True)):
            lengths = []
            for q in group:
                want = r.bind_row(roster[q.i], cache.turns[q.i], q, j)
                row = rows[k]
                assert want == {key: row[key] for key in want}
                out = r.replay(z, row, seen)
                counts[out.stop] += 1
                lengths.append(len(out.feedback))
                k += 1
            assert (timing["batch"], timing["n"], timing["decisions"]) == (
                j,
                len(group),
                sum(lengths),
            )
        assert len(seen) == len(z.infolist()) == meta["unique_packets"]
    assert len(rows) == meta["requests"] == k == 3271
    return dict(stops=counts, requests=k, packets=len(seen), order=meta["order"])


def seal(small, forecast, original, *pins):
    clock = c.start()
    path = fit.fresh("freeze")
    bindings, models, planes, roster = match(small, forecast, original)
    arms = dict(zip(f.ARMS, pins, strict=True))
    with prepare.Planes("panel", planes) as cache:
        result = {}
        for arm, pin in arms.items():
            result[arm] = replay(arm, pin, cache, roster, models[arm], bindings)
            print(arm, result[arm], flush=True)
    assert len({row["order"] for row in result.values()}) == 1
    for arm, pin in arms.items():
        verified(arm, pin)
        bindings[str(fit.E / "replies" / (arm + ".json"))] = pin
    c.verify(bindings)
    print(
        "joint",
        c.save(
            path,
            dict(
                bindings=bindings,
                original=original,
                arms=arms,
                replay=result,
                cost=c.cost(clock),
            ),
        ),
        flush=True,
    )


def releases(pin):
    meta = fit.load("freeze", pin)
    if set(meta["arms"]) != set(f.ARMS):
        raise ValueError("Need both new arms")
    outputs = {}
    for arm, h in meta["arms"].items():
        assert meta["bindings"][str(fit.E / "replies" / (arm + ".json"))] == h
        rec, rows, _, _ = verified(arm, h)
        assert rec["requests"] == meta["replay"][arm]["requests"] == len(rows) == 3271
        outputs[arm] = {(r["id"], r["view"]): r["record"] for r in rows}
        assert len(outputs[arm]) == len(rows)
    return meta, outputs


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        seal(*sys.argv[2:])
    else:
        emit(*sys.argv[1:])
