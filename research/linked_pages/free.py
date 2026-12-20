"""Voluntary, unconstrained replies. Neither scoring nor answer fields are available here."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from zipfile import ZipFile

from equisymbol.visual_dialogue import network, surface
from research.visual_dialogue import capture, responses as r
from research.visual_retention import collect as past
from research.visual_retention import selection as retention
from research.parallel_reading.cases import REPEATED, PANEL
from . import fit, readout
from .fit import f, p, c, device, E, C, W, prepare, loss

ARMS = ("predict", *loss.MODES)
TEST = "order"
EVERYDAY = "everyday"
PAGES = "pages"
FAMILIES = (TEST, EVERYDAY, PAGES)
EDITION = "d34271b31a96c3c191c6770880592f966e75f4f1b0c8944ce7c12d68585610e9"
EARLIER = "185b2843c38ef7d61436533ee8cb7cc264e3a4a68db8e023817af85c634a650a"
EXPERIMENTS = tuple(
    (task, arm) for task in FAMILIES for arm in (ARMS if task == TEST else loss.MODES)
)


def conditions(regular, fork):
    pins = dict(regular=regular, fork=fork)
    pair = [fit.check(k, v) for k, v in pins.items()]
    x, y = pair
    for key in (
        "bindings",
        "seed",
        "prefix",
        "inputs",
        "order",
        "initial",
        "parameters",
        "rehearsal",
    ):
        assert x[key] == y[key], key
    assert x["weights"] != y["weights"]
    baseline = fit.previous.check_arm("predict", f.BASELINE, f.PRIOR)
    assert x["initial"] == baseline["terminal"]
    assert x["gpu"]["base"] == y["gpu"]["base"] == baseline["gpu"]["base"]
    assert baseline["parameters"] == x["parameters"]
    models = dict(predict=baseline, regular=x, fork=y)
    old = c.closed("freeze.json", EDITION)
    assert old["bindings"][str(c.E / "predict.json")] == f.BASELINE
    earlier = c.read(retention.E / "freeze.json", EARLIER)
    c.verify(earlier["bindings"])
    assert (
        earlier["src"] == REPEATED
        and earlier["bindings"][str(c.E / "freeze.json")] == EDITION
    )
    page_info = c.closed("planes-panel.json", old["planes"])
    assert page_info["receipt"] == old["panel"] == PANEL
    bindings = {
        **x["bindings"],
        **c.pins(
            [
                C / "free.py",
                C / "readout.py",
                E / "margins.md",
                retention.C / "collect.py",
                "research/parallel_reading/cases.py",
                *capture.CODE,
            ]
        ),
        **{str(fit.files(k)[0]): v for k, v in pins.items()},
        str(c.E / "freeze.json"): EDITION,
        str(retention.E / "freeze.json"): EARLIER,
        str(c.E / "planes-panel.json"): old["planes"],
        str(retention.E / "sources.json"): earlier["src"],
    }
    c.verify(bindings)
    return bindings, models, old, earlier


def activate(trunk, arm, weights):
    if arm == "predict":
        return capture.activate(trunk, arm, weights)
    delta = network.Update(trunk)
    record = weights[arm]
    delta.load_state_dict(
        fit.load_file(c.check(fit.files(arm)[2], record["weights"])), strict=True
    )
    if fit.learn.digest(delta.state_dict()) != record["terminal"]:
        raise ArithmeticError("Wrong weights")
    return delta.requires_grad_(False).eval().to(trunk.device)


def batches(panel):
    """The view grouping uses source metadata and lengths only."""
    groups = {}
    for item in panel:
        label = (item["task"], item["section"], item["language"])
        groups.setdefault(label, []).append(item)
    for key, part in sorted(groups.items()):
        part.sort(key=lambda q: (q["n"], q["id"]))
        start = 0
        while start < len(part):
            finish = start + 1
            while (
                finish < min(len(part), start + 12)
                and part[finish]["n"] * (finish - start + 1) <= 12288
            ):
                finish += 1
            yield "inline", part[start:finish]
            start = finish


def key(x, v, j):
    return {
        k: x[k]
        for k in ("id", "task", "section", "language", "index", "exchange", "reverse")
    } | dict(
        view=v,
        batch=j,
        limit=p.LIMIT,
        prompt=dict(
            n=x["n"],
            chunks=x["message"]["chunks"],
            ink=x["message"]["ink"],
            images=[i["sha256"] for i in x["message"]["planes"]],
        ),
    )


def summary(times):
    by = {}
    for t in times:
        name = "/".join(t[k] for k in ("task", "section", "language"))
        by.setdefault(name, Counter()).update(
            {
                k: t[k]
                for k in (
                    "n",
                    "prefix",
                    "padded",
                    "decisions",
                    "glyphs",
                    "prepare_s",
                    "generate_s",
                    "store_s",
                )
            }
        )
    return by


def produce(trunk, delta, source, folder):
    ready = device.tick()
    surface.partner()
    start = device.tick()
    records, times, seen = [], [], set()
    with p.Cache(source, training=False) as cache, ZipFile(
        folder / past.FILES[2], "w"
    ) as outputs, (folder / readout.NAME).open("xb") as file:
        monitor = readout.Observe(file)
        panel = cache.turns
        for j, (v, group) in enumerate(batches(panel)):
            x = group[0]
            limit = p.LIMIT
            tick = device.tick()
            reqs = [cache.prompt(t["message"]) for t in group]
            entered = device.tick()
            emitted = network.generate(trunk, reqs, delta, limit=limit, inspect=monitor)
            wrote = device.tick()
            for address, answer in zip(group, emitted, strict=True):
                records.append(
                    {**key(address, v, j), **r.archive(outputs, seen, answer)}
                )
            times.append(
                dict(
                    task=x["task"],
                    section=x["section"],
                    language=x["language"],
                    view=v,
                    batch=j,
                    n=len(group),
                    prefix=sum(len(q.ids) for q in reqs),
                    padded=len(group) * max(len(q.ids) for q in reqs),
                    decisions=sum(len(t.feedback) for t in emitted),
                    glyphs=sum(len(t.displayed.ink) for t in emitted),
                    prepare_s=entered - tick,
                    generate_s=wrote - entered,
                    store_s=device.tick() - wrote,
                )
            )
            if not j % 16:
                print(
                    "respond",
                    j + 1,
                    len(records),
                    x["task"],
                    x["section"],
                    x["language"],
                    v,
                    round(device.tick() - start, 2),
                    flush=True,
                )
    assert len(records) == len(panel) == monitor.calls
    c.rows(folder / past.FILES[0], records)
    c.rows(folder / past.FILES[1], times)
    return dict(
        n=len(records),
        batches=len(times),
        files={k: c.sha(folder / k) for k in (*past.FILES, readout.NAME)},
        unique_packets=len(seen),
        summary=summary(times),
        init_s=start - ready,
        production_s=device.tick() - start,
    )


def paths(task, arm):
    if (task, arm) not in EXPERIMENTS:
        raise ValueError("This release reuses the two original control suites")
    return E / "replies" / task / f"{arm}.json", W / "replies" / task / arm


def run(task, arm, regular, fork):
    clock = c.start()
    dest, home = paths(task, arm)
    if dest.exists() or home.exists():
        raise FileExistsError(dest)
    refs, weights, old, earlier = conditions(regular, fork)
    gpu = {}
    dest.parent.mkdir(parents=True, exist_ok=True)
    home.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=home.parent) as d:
        out = Path(d) / arm
        out.mkdir()
        with device.open_reader(gpu) as trunk:
            delta = activate(trunk, arm, weights)
            if task == TEST:
                result = produce(trunk, delta, weights["regular"]["inputs"], out)
            elif task == EVERYDAY:
                result = past.produce(
                    trunk, delta, *retention.restore(earlier["src"]), out
                )
            elif task == PAGES:
                cases = c.roster(old["panel"])
                with prepare.Planes("panel", old["planes"]) as cache:
                    result = capture.generate(trunk, delta, cache, cases, out)
            else:
                raise ValueError(task)
        assert (
            gpu["base"] == weights[arm]["gpu"]["base"]
            and gpu["allocated_peak"] <= 19 << 30
        )
        c.verify(refs)
        out.rename(home)
    result.update(
        task=task,
        arm=arm,
        bindings=refs,
        weights=weights[arm]["weights"],
        gpu=gpu,
        cost=c.cost(clock),
    )
    print(
        "written",
        task,
        arm,
        c.save(dest, result),
        round(result["production_s"], 3),
        flush=True,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
