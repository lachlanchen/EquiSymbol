"""Keep text and picture groups separate. Authenticate the same signed questions per arm."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys

from research.visual_dialogue import capture, common as c, device, responses as r
from equisymbol.visual_dialogue import network as n, surface
from . import selection as s

FILES = ("responses.jsonl.gz", "runtime.jsonl.gz", "outputs.zip")


def batches(panel):
    for t in s.LIMIT:
        for view in s.VIEWS:
            group = sorted(
                (x for x in panel if x["task"] == t and x["views"][view]),
                key=lambda x: (x["views"][view]["n"], x["i"]),
            )
            for j in range(0, len(group), 16):
                yield view, group[j : j + 16]


def key(x, v, j):
    return dict(
        id=x["id"],
        i=x["i"],
        task=x["task"],
        view=v,
        batch=j,
        limit=x["limit"],
        source=x["wording"] if v == "typed" else x["png"],
        prompt=x["views"][v],
    )


def setup(src, main):
    m = c.closed("freeze.json", main)
    models = {
        arm: c.read(c.E / (arm + ".json"), m["bindings"][str(c.E / (arm + ".json"))])
        for arm in c.ARMS[1:]
    }
    assert models["answers"]["gpu"]["base"] == models["predict"]["gpu"]["base"]
    panel, archive = s.restore(src)
    pins = {
        **c.pins([s.C / "collect.py", *capture.CODE]),
        str(c.E / "freeze.json"): main,
        str(s.E / "sources.json"): src,
    }
    return pins, models, panel, archive


def get(proc, z, x, v):
    raw = None
    if v == "picture":
        raw = z.read(x["png"] + ".png")
        if c.digest(raw) != x["png"]:
            raise ValueError("Damaged request picture")
    if c.digest(x["text"]) != x["wording"]:
        raise ValueError("Altered request")
    req = s.present(proc, x["text"], v, raw)
    if s.info(req) != x["views"][v]:
        raise ValueError("Token or picture mismatch")
    return req


def summary(times):
    result = {}
    for t in s.LIMIT:
        d = {}
        for v in s.VIEWS:
            a = [x for x in times if x["task"] == t and x["view"] == v]
            d[v] = {
                k: sum(x[k] for x in a)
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
        result[t] = d
    return result


def produce(trunk, delta, panel, archive, out):
    start = device.tick()
    proc = device.pp.processor()
    surface.partner()
    load = device.tick()
    seen = set()
    answers = []
    times = []
    with ZipFile(archive) as z, ZipFile(out / FILES[2], "w") as outputs:
        for j, (v, group) in enumerate(batches(panel)):
            t = group[0]["task"]
            clock = device.tick()
            qs = [get(proc, z, x, v) for x in group]
            ready = device.tick()
            results = n.generate(trunk, qs, delta, limit=s.LIMIT[t])
            finished = device.tick()
            for x, y in zip(group, results, strict=True):
                answers.append({**key(x, v, j), **r.archive(outputs, seen, y)})
            times.append(
                dict(
                    task=t,
                    view=v,
                    batch=j,
                    n=len(group),
                    prefix=sum(len(q.ids) for q in qs),
                    padded=len(group) * max(len(q.ids) for q in qs),
                    decisions=sum(len(y.feedback) for y in results),
                    glyphs=sum(len(y.displayed.ink) for y in results),
                    prepare_s=ready - clock,
                    generate_s=finished - ready,
                    store_s=device.tick() - finished,
                )
            )
            if not j % 10:
                print(
                    "respond",
                    j + 1,
                    t,
                    v,
                    len(answers),
                    round(device.tick() - start, 2),
                    flush=True,
                )
    c.rows(out / FILES[0], answers)
    c.rows(out / FILES[1], times)
    return dict(
        summary=summary(times),
        n=len(answers),
        batches=len(times),
        unique_packets=len(seen),
        files={k: c.sha(out / k) for k in FILES},
        init_s=load - start,
        production_s=device.tick() - load,
    )


def path(arm):
    if arm not in c.ARMS:
        raise ValueError("Unknown generator")
    return s.E / (arm + ".json"), s.W / arm


def run(arm, src, main):
    start = c.start()
    dest, home = path(arm)
    if dest.exists() or home.exists():
        raise FileExistsError(dest)
    pins, models, panel, archive = setup(src, main)
    gpu = {}
    with TemporaryDirectory(dir=s.W) as tmp:
        out = Path(tmp) / arm
        out.mkdir()
        with device.open_reader(gpu) as trunk:
            delta = capture.activate(trunk, arm, models)
            report = produce(trunk, delta, panel, archive, out)
        assert gpu["base"] == models["predict"]["gpu"]["base"]
        c.verify(pins)
        out.rename(home)
    report.update(
        arm=arm,
        bindings=pins,
        weights=models.get(arm, {}).get("weights"),
        gpu=gpu,
        cost=c.cost(start),
    )
    print("record", arm, c.save(dest, report))


def checked(arm, pin):
    dest, home = path(arm)
    receipt = c.read(dest, pin)
    c.verify(receipt["bindings"])
    assert receipt["arm"] == arm and set(receipt["files"]) == set(FILES)
    for f, h in receipt["files"].items():
        c.check(home / f, h)
    return receipt, home


def stream(arm, pin):
    receipt, home = checked(arm, pin)
    return c.consume(home / FILES[0], receipt["files"][FILES[0]])


def replay(arm, pin, panel, pins, models):
    receipt, home = checked(arm, pin)
    assert (
        pins == receipt["bindings"]
        and models.get(arm, {}).get("weights") == receipt["weights"]
    )
    assert receipt["gpu"]["base"] == models["predict"]["gpu"]["base"]
    inputs = [key(x, v, j) for j, (v, g) in enumerate(batches(panel)) for x in g]
    seen = set()
    byid = set()
    counts = Counter()
    n = 0
    times = list(c.consume(home / FILES[1], receipt["files"][FILES[1]]))
    assert receipt["summary"] == summary(times)
    with ZipFile(home / FILES[2]) as z:
        for x, y in zip(inputs, stream(arm, pin), strict=True):
            assert (x["i"], x["view"]) not in byid
            byid.add((x["i"], x["view"]))
            assert x == {k: y[k] for k in x}
            answer = r.replay(z, y, seen)
            counts[answer.stop] += 1
            n += len(answer.feedback)
        assert len(seen) == len(z.namelist()) == receipt["unique_packets"]
        assert set(z.namelist()) == {k + ".eqg" for k in seen}
    assert receipt["n"] == len(inputs) == sum(row["n"] for row in times)
    assert n == sum(row["decisions"] for row in times)
    return dict(
        calls=len(inputs),
        order=c.digest(c.orjson.dumps(inputs, option=c.orjson.OPT_SORT_KEYS)),
        stops=counts,
        decisions=n,
    )


def seal(src, main, *digests):
    start = c.start()
    pins, models, panel, _ = setup(src, main)
    arms = dict(zip(c.ARMS, digests, strict=True))
    for a, h in arms.items():
        checked(a, h)
    result = {}
    for a, h in arms.items():
        result[a] = replay(a, h, panel, pins, models)
        print("replayed", a, result[a], flush=True)
    assert len({row["order"] for row in result.values()}) == 1
    for a, h in arms.items():
        checked(a, h)
    pins.update({str(path(a)[0]): h for a, h in arms.items()})
    c.verify(pins)
    print(
        "sealed",
        c.save(
            s.E / "freeze.json",
            dict(arms=arms, bindings=pins, src=src, replay=result, cost=c.cost(start)),
        ),
    )


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        seal(*sys.argv[2:])
    else:
        run(*sys.argv[1:])
