"""Two file lists per model. Optical-only deployment cannot use book weights."""

from __future__ import annotations

import os
import sys
from time import perf_counter
from types import SimpleNamespace
import torch

from equisymbol.grid_reader import System
from radial.stream_unlabelled_reader import CAMERA, CAMERA_SHA
from research.glyph_law.inputs import bounds, receipt
from research.train_stream_glance import signature
from research.question_change import paths as d
from research.visual_phrases import release as prior, initialize as init


from research.evidence_geometry import release as parent
from . import train, inputs as c

ARMS = tuple(a + "_" + v for a in c.ARMS for v in ("grid", "lexical"))
OUT = c.PUBLIC / "release.json"
CODE = ["equisymbol/grid_reader.py", str(c.ROOT / "release.py")]
alphabet = prior.alphabet


def depth(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return 6


def header(arm):
    a, path = arm.split("_")
    return train.paths(a)[0] / (path + ".json")


def bindings(trial, answer, predict, moved):
    baseline = parent.verify(c.ORIGINAL)
    ref = baseline["bindings"]["training"]["posterior"]
    assignment = ref["assignment"]
    second = d.read(train.CHECK, trial)
    assert second["bindings"] == train.binding(second["bindings"]["protocol"])
    fitted = {}
    jobs = []
    masks = []
    for arm, seal in zip(c.ARMS, (answer, predict, moved), strict=True):
        root, path = train.paths(arm)
        record = d.read(path, seal)
        assert second["admitted"] and record["job"] == dict(trial=trial, **second["checks"][arm]["job"])
        data = record["job"]["data"]
        assert record["steps"] == data["count"] == 32388
        assert record["export_check"]["logits_equal"] and record["export_check"]["grid_equal"]
        book = d.check(root / "book.safetensors", record["book_weights"])
        assert book.stat().st_size == record["book_bytes"]
        weights = d.check(root / "reader.safetensors", record["weights"])
        assert weights.stat().st_size == record["bytes"]
        history = d.read(root / "history.json", record["history"])
        course = SimpleNamespace(length=record["steps"] // 3, plan=range(record["steps"]), roster=data)
        traversals = train.summarize(course, history, arm)
        assert traversals == record["traversals"]
        assert all(x["questions"] == 335002 and x["pairs"] == 45842 for x in traversals)
        jobs.append(data)
        masks.append((record["mask_state"], [(x["covered_runs"], x["covered_marks"]) for x in history]))
        fitted[arm] = dict(
            fit=seal,
            weights=record["weights"],
            history=record["history"],
            assignment=assignment,
            signature=record["final"],
            images=record["grid_final"],
            book=record["book_weights"],
        )
    other = d.read(parent.train.paths("posterior")[1], ref["fit"])
    assert jobs[0] == jobs[1] == jobs[2] == other["job"]["data"]
    assert masks[0] == masks[1] == masks[2]
    return dict(
        inputs=[trial, answer, predict, moved],
        training=fitted,
        common=baseline["models"]["deep"]["assets"],
        parent=c.ORIGINAL,
        code={f: d.digest(f) for f in CODE},
        protocol=c.DESIGN,
    )


def files(arm, b):
    root = header(arm).parent
    parts = {}
    key, route = arm.split("_")
    for name, item in b["common"].items():
        if name == "phrases" and route == "grid":
            continue
        if name == "reader":
            path = root / "reader.safetensors"
            pin = b["training"][key]["weights"]
        else:
            path = parent.header("deep").parent / item["path"]
            pin = item["sha256"]
        d.check(path, pin)
        parts[name] = dict(path=os.path.relpath(path, root), sha256=pin, bytes=path.stat().st_size)
    if route == "lexical":
        pin = b["training"][key]["book"]
        filename = d.check(root / "book.safetensors", pin)
        parts["book"] = dict(path=filename.name, sha256=pin, bytes=filename.stat().st_size)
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
        format="equisymbol.grid.v1",
        route=arm.split("_")[1],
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
    key, route = arm.split("_")
    sig = b["training"][key]
    if route == "lexical":
        assert (
            signature(net.reader) == sig["signature"]
            and init.digest(net.reader.book.codes) == sig["assignment"]
        )
    else:
        assert signature(net.reader) == sig["images"] and not hasattr(net.reader, "book")
        assert not set(data).intersection({"book", "phrases"})
        assert not any(count[k] for k in ("assignments", "prefixes", "lexical_keys", "stored_scores"))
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
    if arm.endswith("_blind"):
        key = arm.split("_")[0] + "_grid"
        baseline = System.load(
            header(key), book["models"][key]["manifest"], device=device, capture=False
        )
        return baseline.grid(capture=capture, blind=True)
    return System.load(header(arm), book["models"][arm]["manifest"], device=device, capture=capture)


def main(*args):
    t = perf_counter()
    root = bounds(8, False)
    assert __debug__ and torch.get_num_threads() == 1
    if any(x.exists() for x in (OUT, *map(header, ARMS))):
        raise FileExistsError("Preserve earlier reader manifests")
    b = bindings(*args)
    reports = {arm: create(arm, b) for arm in ARMS}
    short = reports["predict_grid"]["inventory"]
    assert short["total"] == 17533724
    for k in c.ARMS:
        assert reports[k + "_grid"]["inventory"] == short
        assert reports[k + "_lexical"]["inventory"]["total"] == 20779676
    cost = receipt(root, t)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    d.save(OUT, dict(bindings=b, models=reports, alphabet=alphabet(), cost=cost))
    assert verify(d.digest(OUT))["models"] == reports
    print("released", short["total"], d.digest(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
