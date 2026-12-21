"""Closure of a comparison on an entire set of photographed requests."""

import os
from research.visible_subject import study as original
from research.visual_dialogue import common as c
from .portable import A, R as R, PLAN, NETWORKS

PROOF = "9ca305ac87cf4af8f7f7d65cfb0d323176caeb2d1bccdf83bb1d3f8cb1251924"
PROJECTION = "5417a70a600b08fa8ce097f3ea3a282aef63af6972db9089d131932229536d06"
HOME = c.HOME / "local-illustrations"
FILES = ("answers.jsonl.gz", "glyphs.zip")
SAMPLE = 128
SEED = 1200423


def path(stage):
    return A / (stage + ".json")


def begin(stage, gpu=False):
    t = c.start()
    if not gpu and (
        int(c.cost(t)["memory.max"]) > 8 << 30
        or os.environ.get("CUDA_VISIBLE_DEVICES", "") not in ("", "-1")
    ):
        raise ValueError("CPU-only phase")
    if path(stage).exists():
        raise FileExistsError(path(stage))
    HOME.mkdir(mode=0o700, parents=True, exist_ok=True)
    return t


def verify(record, stage):
    expected = {
        str(A / "protocol.md"): PLAN,
        str(path("proof")): PROOF,
        str(NETWORKS): PROJECTION,
    }
    if record["stage"] != stage or not expected.items() <= record["bindings"].items():
        raise ValueError("Unexpected plan, proof or weights")
    c.verify(record["bindings"])


def publish(stage, t, bindings, **data):
    record = dict(stage=stage, bindings=bindings, **data)
    verify(record, stage)
    record["cost"] = c.cost(t)
    pin = c.save(path(stage), record)
    print(stage, pin, round(record["cost"]["wall_s"], 2), flush=True)
    return pin


def load(stage, pin):
    if not pin:
        raise ValueError("External SHA required")
    r = c.read(path(stage), pin)
    verify(r, stage)
    return r, r["bindings"] | {str(path(stage)): pin}


def inputs(pin):
    check, b = original.load("verified", pin)
    release, _ = original.load("answers", check["answers"])
    model, _ = original.load("fit", release["fit"])
    meta, _ = original.load("sources", release["source"])
    cases, source = original.inputs(meta)
    assert (
        meta["qualified"]
        and model["source"] == release["source"]
        and len(cases) == release["total"] == check["checked"]["cases"]
        and len(cases) >= SAMPLE
    )
    return check, release, model, meta, cases, source, b


def records(stage, doc):
    if stage != doc["stage"] or set(doc["files"]) != set(FILES):
        raise ValueError("Incorrect archive")
    folder = HOME / stage
    return c.consume(folder / FILES[0], doc["files"][FILES[0]]), c.check(
        folder / FILES[1], doc["files"][FILES[1]]
    )


def synchronized(reader):
    from time import perf_counter
    import torch

    if reader.reader.net is not None:
        torch.cuda.synchronize(reader.reader.net.device)
    return perf_counter()


def physical(page, put):
    letters = page.view.letters
    out = page.reply
    if out is not None:
        assert out.trace()["payload"] == put(out.packet.payload)
    return dict(
        decision=page.view.title.record(),
        status=page.status,
        packet=None if letters is None else put(letters.payload),
        reply=None if out is None else out.trace(),
        direction=page.view.order,
        general=page.about["called_general"],
        point=page.reading.points["joint"].record(),
    )


def original_action(row, policy="joint"):
    primary = row["arms"][policy]
    name = primary["name"]
    [page] = [p for p in row["pages"] if p["name"] == name]
    return dict(
        decision=primary,
        status=primary["reason"] if name is None else page["status"],
        packet=page["packet"],
        reply=page["reply"],
        direction=row["direction"],
        general=True,
        point=row["points"]["joint"],
    )


def endpoint(row):
    return (row["decision"]["name"], row["status"], row["packet"], row["reply"])
