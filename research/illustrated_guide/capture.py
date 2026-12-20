"""One set of page lookups, two free writers and an all-or-nothing seal."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys

from safetensors.torch import load_file
from equisymbol.visual_dialogue import inline as m, volume as v, reattach as vis
from research.visual_library import capture as heads
from research.visual_dialogue import common as c, device, prepare as planes

from . import fit, choose as d, traces as log, rollout

SEAL = d.E / "freeze.json"


def inputs(address, appearance):
    a, b = (
        fit.check(k, h) for k, h in zip(vis.ARMS, (address, appearance), strict=True)
    )
    for key in (
        "parent",
        "trial",
        "requests",
        "order",
        "planes",
        "bindings",
        "initial",
    ):
        if a[key] != b[key]:
            raise ValueError("Unmatched fits " + key)
    assert a["terminal"] != b["terminal"]
    files = {
        **a["bindings"],
        str(fit.files("address")[0]): address,
        str(fit.files("return")[0]): appearance,
    }
    c.verify(files)
    return files, {"address": a, "return": b}, d.inputs(a["requests"])


def with_titles(files, head):
    path, _ = log.locations(log.HEAD)
    return {**files, str(path): head}


def activate(trunk, arm, spec):
    if arm == log.HEAD:
        return heads.activate(
            trunk, c.read(fit.original.FIT, spec["parent"]), "adapted"
        )
    writer = m.Writer(trunk, "split")
    writer.condition = arm
    writer.load_state_dict(
        load_file(c.check(fit.files(arm)[2], spec["weights"])), strict=True
    )
    return writer.eval().requires_grad_(False).to(trunk.device)


def capture(arm, address, appearance, head=None):
    clock = c.start()
    result, folder = log.locations(arm)
    if result.exists() or folder.exists():
        raise FileExistsError(folder)
    files, specs, source = inputs(address, appearance)
    spec = specs.get(arm, specs["address"])
    if (arm == log.HEAD) != (head is None):
        raise ValueError("Both writers must use the same title release")
    if head is not None:
        decoded = log.inspect(log.HEAD, head, files, spec, source)
        files = with_titles(files, head)
    log.HOME.mkdir(exist_ok=True, parents=True)
    gpu = {}
    counts = Counter()
    seen = set()
    with TemporaryDirectory(dir=log.HOME) as tmp:
        dest = Path(tmp) / arm
        dest.mkdir()
        ledger = []
        times = []
        with v.library() as book, ZipFile(dest / log.FILES[1], "x") as bundle:
            m.surface.partner()
            proc = planes.processor()
            with device.open_reader(gpu) as trunk:
                writer = activate(trunk, arm, spec)
                mark = device.tick()
                for i, r in enumerate(source):
                    args = (book, proc, trunk, writer, r, bundle, seen, counts)
                    if arm == log.HEAD:
                        record, timing = rollout.headings(*args)
                    else:
                        record, timing = rollout.write(*args, decoded[i])
                    ledger.append(record)
                    times.append(timing)
                    if i == 0 or (i + 1) % 8 == 0:
                        print(
                            "replies",
                            arm,
                            i + 1,
                            len(seen),
                            round(device.tick() - mark, 2),
                            flush=True,
                        )
        assert gpu["base"] == spec["gpu"]["base"] and counts["requests"] == (
            4 if arm == log.HEAD else 6
        ) * len(source)
        c.rows(dest / log.FILES[0], ledger)
        c.rows(dest / log.FILES[2], times)
        archived = {s: c.sha(dest / s) for s in log.FILES}
        c.verify(files)
        dest.rename(folder)
    rec = dict(
        arm=arm,
        bindings=files,
        files=archived,
        packets=len(seen),
        seconds=log.account(times),
        counts=counts,
        gpu=gpu,
        cost=c.cost(clock),
    )
    print("release", arm, c.save(result, rec), rec["cost"])


def verify(address, appearance, head, releases):
    if set(releases) != set(vis.ARMS):
        raise ValueError("Both complete output records are required")
    files, specs, source = inputs(address, appearance)
    decoded = log.inspect(log.HEAD, head, files, specs["address"], source)
    files = with_titles(files, head)
    records = {
        arm: log.inspect(arm, releases[arm], files, specs[arm], source, decoded)
        for arm in vis.ARMS
    }
    return files, specs["address"]["requests"], source, records


def freeze(address, appearance, head, a, b):
    clock = c.start()
    if SEAL.exists():
        raise FileExistsError(SEAL)
    releases = {"address": a, "return": b}
    files, requests, source, records = verify(address, appearance, head, releases)
    row = dict(
        address=address,
        appearance=appearance,
        head=head,
        releases=releases,
        bindings=files,
        requests=requests,
        families=len(source),
        counts={k: sum(len(r["turns"]) for r in lgr) for k, lgr in records.items()},
        cost=c.cost(clock),
    )
    print("seal", c.save(SEAL, row), row["cost"])


def reopen(pin):
    rec = c.read(SEAL, pin)
    files, requests, source, records = verify(
        rec["address"], rec["appearance"], rec["head"], rec["releases"]
    )
    if (
        files != rec["bindings"]
        or requests != rec["requests"]
        or rec["families"] != len(source)
    ):
        raise ValueError("Source identity changed")
    assert rec["counts"] == dict.fromkeys(vis.ARMS, len(source) * 6)
    return rec, source, records


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        freeze(*sys.argv[2:])
    else:
        capture(*sys.argv[1:])
