"""Release four independent models. A short reader does not load its teacher."""

from __future__ import annotations

import os
import sys
from time import perf_counter
from types import SimpleNamespace
import torch

from equisymbol.geometry_system import System
from radial.stream_unlabelled_reader import CAMERA, CAMERA_SHA
from research.glyph_law.inputs import bounds, receipt
from research.train_stream_glance import signature
from research.question_change import paths as d
from research.visual_phrases import release as prior, initialize as init

from . import train, reserve as r
from .learning import ARMS, STUDENTS

REFERENCE = "6ac8eee95583e7e9bed4046f76358b231d8cef51efc96d9eec61f7b7ff3e2bce"
PLAN = "ed368ff9294957aa29aa3083d97679a3229beace642a22ab43f90d5beb79d79d"
OUT = r.PUBLIC / "release.json"
CODE = sorted(
    {*train.CODE, *prior.CODE, "equisymbol/geometry_system.py", "research/evidence_geometry/release.py"}
)
alphabet = prior.alphabet


def depth(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return 12 if arm == "deep" else 4


def header(arm):
    return train.paths(arm)[0] / "model.json"


def bindings(deep_trial, deep, short_trial, posterior, forecast, shifted):
    baseline = prior.verify(REFERENCE)
    ref = baseline["bindings"]["training"]["bound"]
    assignment = ref["assignment"]
    d.check(train.requests.OUT, PLAN)
    first, second = d.read(train.TRIAL, deep_trial), d.read(train.CHECK, short_trial)
    assert first["bindings"] == train.binding(PLAN)
    assert second["bindings"] == train.binding(PLAN, deep)
    fitted = {}
    jobs = []
    root_rows = []
    masks = []
    for arm, seal in zip(ARMS, (deep, posterior, forecast, shifted), strict=True):
        root, path = train.paths(arm)
        record = d.read(path, seal)
        trial, pin = (first, deep_trial) if arm == "deep" else (second, short_trial)
        assert trial["admitted"] and record["job"] == dict(trial=pin, **trial["checks"][arm]["job"])
        data = record["job"]["data"]
        jobs.append(data)
        assert record["steps"] == data["count"] == 32388
        assert len(data["orders"]) == 3 and record["export_check"]["logits_equal"]
        file = d.check(root / "reader.safetensors", record["weights"])
        assert file.stat().st_size == record["bytes"]
        history = d.read(root / "history.json", record["history"])
        course = SimpleNamespace(length=record["steps"] // 3, plan=range(record["steps"]), roster=data)
        traversals = train.summarize(course, history, arm)
        assert traversals == record["traversals"]
        assert all(x["questions"] == 335002 and x["pairs"] == 45842 for x in traversals)
        if arm in STUDENTS:
            root_rows.append((record["job"]["start"], record["job"]["parameters"]))
            masks.append(
                (record["mask_state"], [(x["covered_runs"], x["covered_marks"]) for x in history])
            )
        fitted[arm] = dict(
            fit=seal,
            weights=record["weights"],
            history=record["history"],
            assignment=assignment,
            signature=record["final"],
        )
    assert all(job == jobs[0] for job in jobs) and len(set(root_rows)) == 1
    assert masks[0] == masks[1] == masks[2]
    assert second["bindings"]["teacher"] == fitted["deep"]["signature"]
    return dict(
        inputs=[deep_trial, deep, short_trial, posterior, forecast, shifted],
        training=fitted,
        common=baseline["models"]["bound"]["assets"],
        reference=REFERENCE,
        code={f: d.digest(f) for f in CODE},
        protocol=r.DESIGN,
        plan=PLAN,
    )


def files(arm, b):
    root = header(arm).parent
    parts = {}
    for name, item in b["common"].items():
        if name == "reader":
            path = root / "reader.safetensors"
            pin = b["training"][arm]["weights"]
        else:
            path = prior.header("bound").parent / item["path"]
            pin = item["sha256"]
        d.check(path, pin)
        parts[name] = dict(path=os.path.relpath(path, root), sha256=pin, bytes=path.stat().st_size)
    return parts


def create(arm, b):
    file = header(arm)
    data = files(arm, b)
    net = System.assemble(**{k: (file.parent / v["path"], v["sha256"]) for k, v in data.items()})
    count = net.inventory()
    assert len(net.reader.layers) == depth(arm)
    del net
    marks = alphabet()
    spec = dict(
        format="equisymbol.phrase.v1",
        eye=CAMERA_SHA,
        arm=arm,
        files=data,
        alphabet=marks,
        parameters=count["parameters"],
    )
    d.save(file, spec)
    pin = d.digest(file)
    since = perf_counter()
    net = System.load(file, pin)
    elapsed = perf_counter() - since
    assert signature(net.reader) == b["training"][arm]["signature"]
    assert init.digest(net.reader.book.codes) == b["training"][arm]["assignment"]
    assert count == net.inventory()
    pack = sum(x["bytes"] for x in data.values()) + CAMERA.stat().st_size + file.stat().st_size
    return dict(
        manifest=pin,
        layers=depth(arm),
        inventory=count,
        cpu_restore=elapsed,
        assets=data,
        eye_bytes=CAMERA.stat().st_size,
        header_bytes=file.stat().st_size,
        model_bytes=pack,
        with_alphabet_and_fonts=pack + sum(x["bytes"] for x in marks.values()),
    )


def verify(pin):
    book = d.read(OUT, pin)
    b = book["bindings"]
    assert tuple(book["models"]) == ARMS and b == bindings(*b["inputs"])
    for arm, m in book["models"].items():
        spec = d.read(header(arm), m["manifest"])
        assert spec["files"] == m["assets"] == files(arm, b)
        assert spec["alphabet"] == book["alphabet"] == alphabet()
        assert spec["arm"] == arm and m["layers"] == depth(arm)
        assert spec["parameters"] == m["inventory"]["total"]
    return book


def restore(arm, book, device="cpu", capture=False):
    if arm == "bound":
        return prior.restore(arm, d.read(prior.OUT, REFERENCE), device, capture)
    return System.load(header(arm), book["models"][arm]["manifest"], device=device, capture=capture)


def main(*args):
    t = perf_counter()
    root = bounds(8, False)
    assert __debug__ and torch.get_num_threads() == 1
    if any(x.exists() for x in (OUT, *map(header, ARMS))):
        raise FileExistsError("Preserve earlier reader manifests")
    b = bindings(*args)
    reports = {arm: create(arm, b) for arm in ARMS}
    short = reports["posterior"]["inventory"]
    assert all(reports[a]["inventory"] == short for a in STUDENTS)
    assert short["total"] < 20519132 < reports["deep"]["inventory"]["total"]
    cost = receipt(root, t)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    d.save(OUT, dict(bindings=b, models=reports, alphabet=alphabet(), cost=cost))
    assert verify(d.digest(OUT))["models"] == reports
    print("released", short["total"], d.digest(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
