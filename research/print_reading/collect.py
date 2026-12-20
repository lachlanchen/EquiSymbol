"""One free measurement per source and input representation. Outcomes stay unopened."""

from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys
from equisymbol.visual_dialogue import network, surface, prompt, reading
from research.visual_dialogue import device, fit, capture, responses as output
from . import frames
from .frames import W, E, C, c, q, s

START = "7d3e3d8896e8733bbf9c84b6cf7d4d50cc328f3c2e1061b239418fad18bdbc2e"
HELD = "held"
TYPED = "typed"
FILES = ("answers.jsonl.gz", "times.jsonl.gz", "outputs.zip")


def mode(stage):
    if stage == s.FIT:
        return q.VIEWS
    if stage == HELD:
        return (*q.VIEWS, TYPED)
    raise ValueError(stage)


def locations(stage, arm):
    if arm not in mode(stage):
        raise ValueError(arm)
    return E / "answers" / stage / (arm + ".json"), W / "answers" / stage / arm


def plan(rows, arm):
    # Route-independent assignment based only on physical size and fixed horizon.
    blocks = defaultdict(list)
    for ob in rows:
        if arm == TYPED and ob["view"] == "second":
            continue
        blocks[ob["split"], ob["limit"]].append(ob)
    for (_, limit), group in blocks.items():

        def area(x):
            w, h = x["eye"]["size"]
            return w * h

        entries = sorted(group, key=area)
        i = 0
        while i < len(entries):
            k = 4 if limit == 512 else 12
            yield entries[i : i + k]
            i += k


def chosen(proc, z, item, arm, typed):
    if arm != TYPED:
        raw, g = frames.recover(z, item)
        return q.present(proc, raw, g, arm)
    # This route alone gets the original keyboard spelling, never the picture.
    key = item["id"]
    value = reading.channel(reading.spelled(typed[key])).lexical(proc.tokenizer)
    assert value == typed[key]
    return prompt.request(proc, value, as_picture=False), TYPED, None


def identify(o, arm):
    return {k: o[k] for k in ("id", "i", "group", "split", "limit", "frame")} | dict(
        view="typed" if arm == TYPED else o["view"], transcript=o["marks"]
    )


def data(stage, arm, pin):
    items, archive = frames.verified(stage, pin)
    if arm != TYPED:
        return items, archive, None
    manifest = c.read(E / ("camera-" + stage + ".json"), pin)["inputs"]
    typed = {
        x["id"]: x["text"]
        for split in frames.sets(stage)
        for x in s.roster(manifest, split)
    }
    assert len(typed) == len(set(x["id"] for x in items))
    return items, archive, typed


def bindings(stage, camera, issued):
    if stage == s.FIT:
        if issued != "-":
            raise ValueError("Choices are learned only after the training answers.")
        extra = {}
    else:
        decisions = c.read(E / "decision.json", issued)
        assert decisions["camera"] == camera and decisions["model"] == START
        c.verify(decisions["bindings"])
        extra = {str(E / "decision.json"): issued}
    return {
        **extra,
        **frames.deps(),
        **c.pins(
            [
                C / "collect.py",
                *capture.CODE,
                *device.DEVICE_CODE,
                s.prior.C / "selection.py",
            ]
        ),
        str(E / ("camera-" + stage + ".json")): camera,
        str(c.E / "predict.json"): START,
    }


def generate(trunk, delta, inputs, arm, folder):
    rows, archive, typed = inputs
    init = device.tick()
    proc = device.pp.processor()
    surface.partner()
    start = device.tick()
    records = []
    times = []
    seen = set()
    with ZipFile(archive) as src, ZipFile(folder / FILES[2], "w") as dst:
        for j, group in enumerate(plan(rows, arm)):
            t0 = device.tick()
            requests = []
            stamps = []
            for row in group:
                ask, effective, reason = chosen(proc, src, row, arm, typed)
                requests.append(ask)
                stamps.append(
                    {
                        **identify(row, arm),
                        "batch": j,
                        "prompt": s.prior.info(ask),
                        "effective": effective,
                        "fallback": reason,
                    }
                )
            t1 = device.tick()
            answers = network.generate(trunk, requests, delta, limit=group[0]["limit"])
            t2 = device.tick()
            for key, response in zip(stamps, answers, strict=True):
                records.append({**key, **output.archive(dst, seen, response)})
            times.append(
                dict(
                    batch=j,
                    n=len(group),
                    prefix=sum(len(v.ids) for v in requests),
                    padded=max(len(v.ids) for v in requests) * len(group),
                    generate_s=t2 - t1,
                    prepare_s=t1 - t0,
                    write_s=device.tick() - t2,
                    decisions=sum(len(v.feedback) for v in answers),
                )
            )
            if j % 12 == 0:
                print(arm, len(records), round(t2 - start, 2), flush=True)
    c.rows(folder / FILES[0], records)
    c.rows(folder / FILES[1], times)
    return dict(
        wall_s=device.tick() - start,
        setup_s=start - init,
        packets=len(seen),
        batches=len(times),
        n=len(records),
        files={name: c.sha(folder / name) for name in FILES},
        sums={k: sum(r[k] for r in times) for k in times[0] if k != "batch"},
    )


def collect(stage, arm, pin, issued):
    tick = c.start()
    dest, path = locations(stage, arm)
    if dest.exists() or path.exists():
        raise FileExistsError(path)
    pins = bindings(stage, pin, issued)
    c.verify(pins)
    inputs = data(stage, arm, pin)
    learned = fit.check_arm("predict", START)
    path.parent.mkdir(exist_ok=True, parents=True)
    gpu = {}
    with TemporaryDirectory(dir=path.parent) as tmp:
        folder = Path(tmp) / arm
        folder.mkdir()
        with device.open_reader(gpu) as trunk:
            delta = capture.activate(trunk, "predict", dict(predict=learned))
            record = generate(trunk, delta, inputs, arm, folder)
        assert (
            gpu["base"] == learned["gpu"]["base"] and gpu["allocated_peak"] <= 19 << 30
        )
        c.verify(pins)
        folder.rename(path)
    record.update(
        stage=stage,
        arm=arm,
        camera=pin,
        choices=issued,
        weights=learned["weights"],
        bindings=pins,
        gpu=gpu,
        cost=c.cost(tick),
    )
    print("generated", arm, c.save(dest, record), record["n"], record["wall_s"])


if __name__ == "__main__":
    collect(*sys.argv[1:])
