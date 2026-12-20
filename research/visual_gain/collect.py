"""Paired generation and complete pre-reference replay for the learned switch."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys
import numpy as np

from research.visual_dialogue import (
    prepare,
    capture,
    common as c,
    device,
    responses as r,
)
from equisymbol.visual_dialogue import benefit, network as n, surface
from . import roster as q, inputs as b, planes

FILES = capture.FILES + ("state.f32",)
OUT = q.E / "replies"
HOME = q.W / "replies"


def session(trunk, info, arm, fit):
    if arm == "adaptive":
        coefficients = benefit.restore(b.WEIGHT, fit["weights"], trunk.device)
        return benefit.Policy(capture.activate(trunk, "predict", info), coefficients)
    if arm not in b.CAL:
        raise ValueError("Unregistered condition")
    return benefit.Policy(capture.activate(trunk, arm, info))


def identify(part, arm):
    if not (
        part == "cal"
        and arm in b.CAL
        or part == "wmt23"
        and arm in b.ARMS
        or part == "visual"
        and arm == "adaptive"
    ):
        raise ValueError("Unexpected arm")
    name = part + "-" + arm
    return OUT / (name + ".json"), HOME / name


def groups(cache, part, cases):
    if part == "visual":
        for j, batch in enumerate(r.plan(cache.turns)):
            yield [
                (
                    r.bind_row(cases[z.i], cache.turns[z.i], z, j),
                    cache.turns[z.i]["variants"][z.key],
                )
                for z in batch
            ]
    else:
        for j, batch in enumerate(cache.groups):
            yield [(cache.row(i, j), cache.turns[i]["shape"]) for i in batch]


def data(part, tensors):
    return (
        prepare.Planes("panel", b.PANEL)
        if part == "visual"
        else planes.Data(part, tensors)
    )


def checked_fit(pin, tensors):
    obj = c.read(q.E / "fit.json", pin)
    assert (
        obj["planes"] == tensors
        and obj["width"] == benefit.WIDTH
        and obj["threshold"] == benefit.COST
    )
    c.verify(obj["bindings"])
    c.check(b.WEIGHT, obj["weights"])
    return obj


def links(part, arm, tensors, trained):
    bindings, cases, parents = b.bind(tensors)
    if (part == "cal") != (trained is None):
        raise ValueError("Invalid predecessor")
    fit = None
    if trained is not None:
        fit = checked_fit(trained, tensors)
        bindings[str(q.E / "fit.json")] = trained
    return bindings, cases, parents, fit


def run(part, arm, tensors, trained=None):
    start = c.start()
    dest, folder = identify(part, arm)
    if dest.exists() or folder.exists():
        raise FileExistsError(dest)
    bindings, cases, parents, fit = links(part, arm, tensors, trained)
    HOME.mkdir(parents=True, exist_ok=True)
    gpu = {}
    records = []
    timing = []
    seen = set()
    fractions = Counter()
    with data(part, tensors) as cache, TemporaryDirectory(dir=HOME) as tmp:
        out = Path(tmp) / "data"
        out.mkdir()
        schedule = list(groups(cache, part, cases))
        with device.open_reader(gpu) as trunk, ZipFile(out / FILES[2], "w") as z, (
            out / FILES[3]
        ).open("xb") as f:
            policy = session(trunk, parents, arm, fit)
            surface.partner()
            first = device.tick()
            for j, items in enumerate(schedule):
                before = device.tick()
                inputs = [cache.prompt(shape) for _, shape in items]
                ready = device.tick()
                answers = n.generate(trunk, inputs, policy, limit=items[0][0]["limit"])
                end = device.tick()
                x = policy.state.float().cpu().numpy().astype("<f4", copy=False)
                assert x.shape == (len(items), benefit.WIDTH) and np.isfinite(x).all()
                f.write(x.tobytes())
                values = (
                    policy.values.cpu().tolist()
                    if arm == "adaptive"
                    else [None] * len(items)
                )
                for (row, _), reply, v in zip(items, answers, values, strict=True):
                    active = (
                        bool(v > benefit.COST) if v is not None else arm == "predict"
                    )
                    fractions["adapted" if active else "off"] += 1
                    records.append(
                        dict(**row, active=active, score=v, **r.archive(z, seen, reply))
                    )
                written = device.tick()
                timing.append(
                    dict(
                        batch=j,
                        n=len(items),
                        max_prompt=max(t["n"] for t, _ in items),
                        prompt=sum(t["n"] for t, _ in items),
                        decisions=sum(len(a.feedback) for a in answers),
                        padded_decisions=len(items)
                        * max(len(a.feedback) for a in answers),
                        shapes=sum(len(a.raw) for a in answers),
                        glyphs=sum(len(a.displayed.ink) for a in answers),
                        load_s=ready - before,
                        network_and_stream_s=end - ready,
                        archive_s=written - end,
                    )
                )
                if j % 16 == 0 or j + 1 == len(schedule):
                    print(
                        part,
                        arm,
                        j + 1,
                        len(schedule),
                        len(records),
                        round(written - first, 2),
                        flush=True,
                    )
        assert gpu["base"] == parents["predict"]["gpu"]["base"]
        c.rows(out / FILES[0], records)
        c.rows(out / FILES[1], timing)
        c.verify(bindings)
        release = dict(
            bindings=bindings,
            part=part,
            arm=arm,
            planes=tensors,
            fit=trained,
            weights=parents["predict"]["weights"] if arm != "untouched" else None,
            selections=fractions,
            n=len(records),
            packets=len(seen),
            batches=len(schedule),
            throughput=capture.summarize(timing),
            files={k: c.sha(out / k) for k in FILES},
            gpu=gpu,
            cost=c.cost(start),
        )
        dest.parent.mkdir(exist_ok=True, parents=True)
        out.rename(folder)
    print("release", c.save(dest, release), release["cost"], flush=True)


def open_files(part, arm, pin):
    dest, folder = identify(part, arm)
    meta = c.read(dest, pin)
    assert (part, arm) == (meta["part"], meta["arm"]) and set(meta["files"]) == set(
        FILES
    )
    c.verify(meta["bindings"])
    for k, v in meta["files"].items():
        c.check(folder / k, v)
    return meta, folder


def records(part, arm, pin):
    meta, folder = open_files(part, arm, pin)
    rows = list(c.consume(folder / FILES[0], meta["files"][FILES[0]]))
    x = np.fromfile(folder / FILES[3], dtype="<f4").reshape(len(rows), benefit.WIDTH)
    assert len(rows) == meta["n"] and np.isfinite(x).all()
    return rows, x


def plan_flags(x, w):
    x = x.astype("f8")
    return (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)) @ w[
        :-1
    ] + w[-1]


def replay(part, arm, pin, tensors, trained, cache, cases, bindings):
    meta, folder = open_files(part, arm, pin)
    assert (
        meta["planes"] == tensors
        and meta["fit"] == trained
        and meta["bindings"] == bindings
    )
    rows, x = records(part, arm, pin)
    v = plan_flags(x, np.fromfile(b.WEIGHT, dtype="<f8")) if arm == "adaptive" else None
    times = list(c.consume(folder / FILES[1], meta["files"][FILES[1]]))
    assert meta["batches"] == len(times) and meta["throughput"] == capture.summarize(
        times
    )
    seen = set()
    counted = Counter()
    stops = Counter()
    i = 0
    drift = 0.0
    with ZipFile(folder / FILES[2]) as z:
        for j, (items, cost) in enumerate(
            zip(groups(cache, part, cases), times, strict=True)
        ):
            lengths = []
            shapes = 0
            glyphs = 0
            for expected, _ in items:
                row = rows[i]
                assert expected == {k: row[k] for k in expected}
                if v is None:
                    assert row["score"] is None and row["active"] == (arm == "predict")
                else:
                    drift = max(drift, abs(v[i] - row["score"]))
                    assert drift < 1e-11 and row["active"] == (v[i] > benefit.COST) == (
                        row["score"] > benefit.COST
                    )
                counted["adapted" if row["active"] else "off"] += 1
                answer = r.replay(z, row, seen)
                lengths.append(len(answer.feedback))
                shapes += len(answer.raw)
                glyphs += len(answer.displayed.ink)
                stops[answer.stop] += 1
                i += 1
            assert (
                j,
                len(items),
                sum(t["n"] for t, _ in items),
                max(t["n"] for t, _ in items),
                sum(lengths),
                max(lengths) * len(items),
                shapes,
                glyphs,
            ) == tuple(
                cost[k]
                for k in (
                    "batch",
                    "n",
                    "prompt",
                    "max_prompt",
                    "decisions",
                    "padded_decisions",
                    "shapes",
                    "glyphs",
                )
            )
        assert (
            i == len(rows)
            and len(seen) == len(z.infolist()) == meta["packets"]
            and counted == meta["selections"]
        )
    return dict(
        calls=i,
        stops=stops,
        selections=counted,
        states=meta["files"][FILES[3]],
        max_score_difference=float(drift),
    )


def seal(part, tensors, *pins):
    start = c.start()
    primary = part == "cal"
    trained = None if primary else pins[0]
    arms = b.CAL if primary else b.ARMS if part == "wmt23" else ("adaptive",)
    pins = dict(zip(arms, pins if primary else pins[1:], strict=True))
    dest = q.E / (part + "-freeze.json")
    if dest.exists():
        raise FileExistsError(dest)
    bindings, cases, _, _ = links(part, arms[0], tensors, trained)
    result = {}
    with data(part, tensors) as cache:
        for arm, h in pins.items():
            result[arm] = replay(part, arm, h, tensors, trained, cache, cases, bindings)
            print(arm, result[arm], flush=True)
    if len({r["states"] for r in result.values()}) != 1:
        raise ArithmeticError("Different prompt states before the decision layer")
    bindings.update({str(identify(part, a)[0]): h for a, h in pins.items()})
    obj = dict(
        bindings=bindings,
        part=part,
        planes=tensors,
        fit=trained,
        arms=pins,
        replay=result,
        cost=c.cost(start),
    )
    c.verify(bindings)
    print("freeze", c.save(dest, obj), obj["cost"], flush=True)


def closure(part, pin):
    obj = c.read(q.E / (part + "-freeze.json"), pin)
    c.verify(obj["bindings"])
    arms = b.CAL if part == "cal" else b.ARMS if part == "wmt23" else ("adaptive",)
    if (
        obj["part"] != part
        or set(obj["arms"]) != set(arms)
        or set(obj["replay"]) != set(arms)
    ):
        raise ValueError("Unclosed comparison")
    if part != "cal":
        checked_fit(obj["fit"], obj["planes"])
    for arm, h in obj["arms"].items():
        assert obj["bindings"][str(identify(part, arm)[0])] == h
        meta, _ = open_files(part, arm, h)
        assert (
            meta["planes"] == obj["planes"]
            and meta["fit"] == obj["fit"]
            and meta["n"] == obj["replay"][arm]["calls"]
        )
    return obj


def targets(part, pin):
    if part not in ("cal", "wmt23"):
        raise ValueError("No target ledger for this partition")
    proof = closure(part, pin)
    info = c.read(q.E / "cohort.json", b.POPULATION)[part]
    labels = list(c.consume(q.DATA / (part + ".answers.jsonl.gz"), info["labels"]))
    cases = q.inputs(part, b.POPULATION)
    assert [x["id"] for x in labels] == [x["id"] for x in cases] and len(
        labels
    ) == info["n"]
    return proof, cases, labels


if __name__ == "__main__":
    {"run": run, "seal": seal}[sys.argv[1]](*sys.argv[2:])
