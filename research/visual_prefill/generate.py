"""Generate complete answers from photographic bytes, with no typed question path."""

from collections import defaultdict, Counter
from tempfile import TemporaryDirectory
from pathlib import Path
from zipfile import ZipFile
import sys

from safetensors.torch import load_file
from equisymbol.visual_dialogue import prompt, network, surface
from equisymbol.visual_dialogue.second_look import SecondLook, PhotoUpdate
from research.visual_dialogue import responses
from research.parallel_reading import fit as baseline, free as reference
from . import fit
from .fit import p, f, learn, c, C, E, W, device

ARMS = ("predict", "regular", *learn.ARMS)
FILES = ("answers.jsonl.gz", "times.jsonl.gz", "pixels.zip")


def methods(answer, anticipate):
    reg = baseline.check("regular", f.DIRECT)
    assert reg["prefix"] == f.OLD_INPUTS
    pins = {"answer": answer, "anticipate": anticipate}
    records = {arm: fit.check(arm, key) for arm, key in pins.items()}
    a, b = records.values()
    for name in ("initial", "bindings", "prefix", "seed"):
        assert a[name] == b[name]
    assert a["terminal"] != b["terminal"]
    refs, parent, pre = fit.starting(a["prefix"])
    assert reg["initial"] == parent["terminal"]
    assert reg["gpu"]["base"] == parent["gpu"]["base"]
    refs.update({str(fit.paths(arm)[0]): key for arm, key in pins.items()})
    refs[str(baseline.files("regular")[0])] = f.DIRECT
    refs.update(
        c.pins(
            [
                C / "generate.py",
                c.R / "responses.py",
                c.R / "capture.py",
                "research/parallel_reading/free.py",
                "research/parallel_reading/fit.py",
            ]
        )
    )
    c.verify(refs)
    return refs, dict(**records, predict=parent, regular=reg), pre["inputs"]


def plan(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"], row["limit"]].append(row)
    for (_, limit), items in groups.items():
        candidates = sorted(items, key=lambda x: x["positions"])
        n = 4 if limit > 256 else 12
        for j in range(0, len(items), n):
            yield candidates[j : j + n]


def paths(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return E / "answers" / (arm + ".json"), W / "answers" / arm


def active(trunk, weights, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm in ("predict", "regular"):
        return reference.activate(trunk, arm, weights), None
    model = SecondLook()
    model.load_state_dict(
        load_file(c.check(fit.paths(arm)[2], weights[arm]["weights"]))
    )
    assert fit.audit.digest(model.state_dict()) == weights[arm]["terminal"]
    return f.base(trunk, weights["predict"]), model.eval().requires_grad_(False).to(
        trunk.device
    )


def summarize(times):
    return {
        k: sum(t[k] for t in times)
        for k in [
            "prepare_s",
            "generate_s",
            "archive_s",
            "actions",
            "n",
            "positions",
            "padded",
        ]
    }


def produce(trunk, delta, reader, arm, panel, archive, out):
    proc = device.pp.processor()
    first = device.tick()
    surface.partner()
    start = device.tick()
    rows = []
    times = []
    seen = set()
    with ZipFile(archive) as src, ZipFile(out / FILES[2], "x") as dst:
        for j, items in enumerate(plan(panel)):
            t0 = device.tick()
            requests = []
            for x in items:
                raw = src.read(x["png"] + ".png")
                assert c.digest(raw) == x["png"]
                ask = prompt.request(proc, raw)
                assert (
                    p.s.earlier.prior.info(ask) == x["prompt"]
                    and len(ask.ids) == x["positions"]
                    and len(ask.planes) == 1
                )
                requests.append(ask)
            lens = [len(t.ids) for t in requests]
            run = delta if reader is None else PhotoUpdate(delta, reader, lens)
            t1 = device.tick()
            outputs = network.generate(trunk, requests, run, limit=items[0]["limit"])
            t2 = device.tick()
            for x, y in zip(items, outputs, strict=True):
                rows.append(
                    dict(arm=arm, batch=j, **x, **responses.archive(dst, seen, y))
                )
            times.append(
                dict(
                    batch=j,
                    n=len(items),
                    positions=sum(lens),
                    padded=len(lens) * max(lens),
                    prepare_s=t1 - t0,
                    generate_s=t2 - t1,
                    archive_s=device.tick() - t2,
                    actions=sum(len(y.feedback) for y in outputs),
                )
            )
            if j % 16 == 0:
                print(arm, len(rows), round(device.tick() - start, 3), flush=True)
    assert len(rows) == len(panel)
    c.rows(out / FILES[0], rows)
    c.rows(out / FILES[1], times)
    return dict(
        init_s=start - first,
        production_s=device.tick() - start,
        batches=len(times),
        n=len(rows),
        counts=Counter(r["group"] for r in rows),
        summary=summarize(times),
        distinct=len(seen),
        files={k: c.sha(out / k) for k in FILES},
    )


def issue(arm, answer, anticipate):
    tick = c.start()
    path, base = paths(arm)
    if path.exists() or base.exists():
        raise FileExistsError(path)
    refs, weights, inputs = methods(answer, anticipate)
    panel, assets = p.panel(inputs)
    gpu = {}
    base.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=base.parent) as temp:
        out = Path(temp) / "release"
        out.mkdir()
        with device.open_reader(gpu) as trunk:
            assert gpu["base"] == weights["predict"]["gpu"]["base"]
            delta, reader = active(trunk, weights, arm)
            info = produce(trunk, delta, reader, arm, panel, assets, out)
        c.verify(refs)
        out.rename(base)
    print(
        "replies",
        arm,
        c.save(
            path,
            dict(
                bindings=refs,
                arm=arm,
                answer=answer,
                anticipate=anticipate,
                inputs=inputs,
                terminal=weights[arm]["terminal"],
                gpu=gpu,
                **info,
                cost=c.cost(tick),
            ),
        ),
        info["summary"],
    )


if __name__ == "__main__":
    issue(*sys.argv[1:])
