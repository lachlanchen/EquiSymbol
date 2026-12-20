"""Capture every reply before reading the two scoring keys."""

from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from safetensors.torch import load_file
from equisymbol.visual_dialogue import (
    columns,
    surface,
    prompt,
    library,
    network as n,
    volume as v,
)
from research.visual_library import capture as previous, ledger
from research.visual_dialogue import common as c, device, responses
from . import choose as d, fit, prepare, records as log


def inputs(sources, parent, whole, remove):
    initial = fit.parent.check(parent)
    updated = {k: fit.check(k, h) for k, h in (("whole", whole), ("remove", remove))}
    assert all(m["parent"] == parent for m in updated.values())
    assert updated["whole"]["trial"] == updated["remove"]["trial"]
    trial = c.read(fit.TRIAL, updated["whole"]["trial"])
    assert c.read(prepare.LABEL, trial["planes"])["source"] == sources
    files = {
        **trial["bindings"],
        str(fit.TRIAL): updated["whole"]["trial"],
        **c.pins([d.R / "capture.py", d.R / "records.py", *ledger.CODE]),
        **{
            str(fit.locations(k)[0]): h
            for k, h in (("whole", whole), ("remove", remove))
        },
    }
    c.verify(files)
    rows = d.inputs(sources) + d.old.source(d.LIB, "review")
    assert len({r["family"] for r in rows}) == len(rows)
    return files, rows, dict(original=initial, **updated)


def load(trunk, arm, spec):
    weight = fit.parent.WEIGHTS if arm == "original" else fit.locations(arm)[2]
    delta = n.Update(trunk)
    delta.load_state_dict(load_file(c.check(weight, spec["weights"])), strict=True)
    return delta.requires_grad_(False).eval().to(trunk.device)


def write(book, proc, trunk, net, r, z, seen, counts):
    start = device.tick()
    asks = [
        prompt.Plane.prepare(proc, ledger.picture(q), prompt.ASK)
        for q in r["questions"]
    ]
    assert len(asks) == 4
    ready = device.tick()
    titles = library.titles(trunk, proc, asks, net)
    heading = device.tick()
    entries = [library.read_page(book, title) for title in titles]
    tables = [page for page, status in entries]
    accessed = device.tick()
    actual = previous.page_jobs(trunk, proc, net, asks, tables, False)
    answered = device.tick()
    controls = log.supplied(book, r)
    views = {
        key: previous.page_jobs(trunk, proc, net, asks, [table] * 4, key == "blind")
        for key, table in controls.items()
    }
    supplied = device.tick()
    turns = []
    for i, (q, head, (table, status)) in enumerate(
        zip(r["questions"], titles, entries, strict=True)
    ):
        items = {}
        for key, t in {"actual": table, **controls}.items():
            answer = actual[i] if key == "actual" else views[key][i]
            if t is None:
                assert answer is None and key == "actual"
                items[key] = None
                continue
            items[key] = dict(
                input=ledger.summary(t, key == "blind"),
                answer=ledger.archive(z, seen, answer),
            )
            counts[key] += 1
        turns.append(
            dict(
                question=q["question"],
                status=status,
                title=dict(limit=columns.MAX_TITLE, **responses.archive(z, seen, head)),
                views=items,
            )
        )
        counts["earlier" if "pool" in r else "new"] += 1
    end = device.tick()
    return dict(source=log.identity(r), turns=turns), dict(
        rank=r["rank"],
        load=ready - start,
        heading=heading - ready,
        lookup=accessed - heading,
        actual=answered - accessed,
        controls=supplied - answered,
        archive=end - supplied,
    )


def capture(arm, *pins):
    t = c.start()
    dest, folder = log.locations(arm)
    if dest.exists() or folder.exists() or log.SEAL.exists():
        raise FileExistsError(dest)
    files, rows, models = inputs(*pins)
    gpu = {}
    spec = models[arm]
    counts = Counter()
    seen = set()
    log.HOME.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=log.HOME) as tmp:
        staging = Path(tmp) / arm
        staging.mkdir()
        items = []
        timing = []
        with v.library() as book, ZipFile(staging / log.FILES[1], "x") as z:
            surface.partner()
            proc = prepare.views.processor()
            with device.open_reader(gpu) as trunk:
                net = load(trunk, arm, spec)
                now = device.tick()
                for j, row in enumerate(rows, 1):
                    record, times = write(book, proc, trunk, net, row, z, seen, counts)
                    items.append(record)
                    timing.append(times)
                    if j == 1 or j % 8 == 0:
                        print(
                            arm, j, len(seen), round(device.tick() - now, 3), flush=True
                        )
        assert gpu["base"] == spec["gpu"]["base"] and counts["earlier"] == 896
        c.rows(staging / log.FILES[0], items)
        c.rows(staging / log.FILES[2], timing)
        archive = {name: c.sha(staging / name) for name in log.FILES}
        c.verify(files)
        staging.rename(folder)
    result = dict(
        arm=arm,
        source=pins[0],
        weights=spec["weights"],
        bindings=files,
        files=archive,
        packets=len(seen),
        counts=counts,
        gpu=gpu,
        seconds={k: sum(x[k] for x in timing) for k in timing[0] if k != "rank"},
        cost=c.cost(t),
    )
    print("recorded", arm, c.save(dest, result), counts, result["cost"], flush=True)


def restore(pins, replies):
    files, rows, models = inputs(*pins)
    outputs = {}
    for arm, pin in zip(log.ARMS, replies, strict=True):
        card = c.read(log.locations(arm)[0], pin)
        assert card["weights"] == models[arm]["weights"] and card["source"] == pins[0]
        outputs[arm] = log.read(arm, pin, files, rows)
    return files, rows, outputs


def seal(*args):
    t = c.start()
    if log.SEAL.exists():
        raise FileExistsError(log.SEAL)
    pins, replies = args[:4], args[4:]
    files, rows, outputs = restore(pins, replies)
    body = dict(
        inputs=pins,
        replies=replies,
        bindings=files,
        counts={k: len(v) for k, v in outputs.items()},
        n=len(rows),
        cost=c.cost(t),
    )
    print("verified", c.save(log.SEAL, body), body["cost"], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        seal(*sys.argv[2:])
    else:
        capture(*sys.argv[1:])
