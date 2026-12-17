"""Share a single bound reader across all five six-block conditions."""

import gc
import os
import sys
from time import perf_counter

from equisymbol.illustrated_reader import Illustrated
from research.glyph_law.inputs import bounds
from research.emit_stream_inline import receipt
from research.stream_legend import read, sha, write
from research.question_change import paths as d
from research.visual_boundaries import train as camera, emit as e
from . import train as t, course as c, panel as m

ARMS = ("base", "predict", *t.learn.ARMS)
ALL = ARMS
OUT = m.PUBLIC / "release.json"
CAMERA = "59bd293fe4d76479e6aa2ea93361fd758435d60647778d86778299b7f7c48439"
PRIOR = "4d5ca0e428bdbc6a8a00c0d70c12e86670cf7fe5f2cb1fd6d942797690ec524d"
BUDGET = 21275320


def header(name):
    if name not in ARMS:
        raise ValueError(name)
    return m.HOME / (name + ".json")


def asset(path, pin):
    path = d.check(path, pin)
    return dict(path=os.path.relpath(path, m.HOME), sha256=pin, bytes=path.stat().st_size)


def bind(trial, balanced, mapped, coupled):
    q = e.verify(PRIOR)
    assert q["bindings"]["detector"] == CAMERA and q["bindings"]["sources"] == m.before.PRIOR
    b = c.source.reader.verify(c.source.BOUND)
    info = b["models"]["bound"]
    original = asset(c.source.reader.header("bound"), info["manifest"])
    det = d.read(camera.OUT, CAMERA)
    observation = asset(camera.STATE, det["weights"])
    assert det["parameters"] == q["detector"]
    adapters = {"predict": asset(c.PARENT, c.WEIGHTS)}
    for name, pin in zip(t.learn.ARMS, (balanced, mapped, coupled), strict=True):
        folder, f = t.paths(name)
        trained = t.restore(pin, name, trial)
        assert t.io.signature(trained) == read(f)["adapter"]
        adapters[name] = asset(folder / "adapter.safetensors", read(f)["weights"])
    return dict(
        mixed=c.MIXED,
        training=[trial, balanced, mapped, coupled],
        reader=original,
        detector=observation,
        adapters=adapters,
        detector_fit=CAMERA,
        previous=PRIOR,
        reference=q["bindings"]["language"],
        threshold=det["calibration"]["threshold"],
        base=info["inventory"]["total"],
        trained=t.v.ENTRIES,
        camera=det["parameters"],
        resources=info["model_bytes"],
        support=info["with_alphabet_and_fonts"],
        code={
            str(z): sha(z)
            for z in (
                m.CODE / "release.py",
                "equisymbol/illustrated_reader.py",
                "equisymbol/visual_roles.py",
                "equisymbol/phrase_execution.py",
                "equisymbol/visual_boundaries.py",
                "equisymbol/drawing_stream.py",
                "equisymbol/phrase_system.py",
            )
        },
    )


def spec(b, arm):
    files = dict(reader=b["reader"], detector=b["detector"])
    total = b["base"] + b["camera"]
    if arm != "base":
        files["adapter"] = b["adapters"][arm]
        total += b["trained"]
    return dict(
        format="equisymbol.illustrated.reader.v1",
        arm=arm,
        files=files,
        threshold=b["threshold"],
        entries=total,
    )


def sizes(b, arm):
    body = spec(b, arm)
    additions = header(arm).stat().st_size + sum(
        f["bytes"] for k, f in body["files"].items() if k != "reader"
    )
    return dict(
        manifest=sha(header(arm)),
        entries=body["entries"],
        assets=b["resources"] + additions,
        assets_with_support=b["support"] + additions,
        within_budget=body["entries"] <= BUDGET,
    )


def verify(pin):
    q = d.read(OUT, pin)
    z = q["bindings"]
    assert bind(*z["training"]) == z
    for k in ARMS:
        assert read(header(k)) == spec(z, k) and q["sizes"][k] == sizes(z, k)
    return q


def publish(*pins):
    start = perf_counter()
    root = bounds(8, False)
    if OUT.exists() or any(header(k).exists() for k in ARMS):
        raise FileExistsError("Keep release")
    b = bind(*pins)
    info = {}
    for arm in ARMS:
        write(header(arm), spec(b, arm))
        detail = sizes(b, arm)
        n = Illustrated.load(header(arm), detail["manifest"])
        assert (
            n.entries == detail["entries"]
            and t.io.signature(n.base.reader) == t.read(c.OUT)["bindings"]["base"]["signature"]
        )
        info[arm] = detail
        del n
        gc.collect()
    write(OUT, dict(bindings=b, sizes=info, budget=BUDGET, cost=receipt(root, start)))
    print(info, sha(OUT), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    publish(*sys.argv[1:])
