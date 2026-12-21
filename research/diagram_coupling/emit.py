"""Cached one-page decisions on the science corpus. No keyed answer field.

Save after each complete diagram. One of the sibling sheets changes the source
photograph. All computations for that batch use its replacement page.
"""

from collections import Counter
from contextlib import nullcontext
from pathlib import Path
import sys
from time import perf_counter

import torch

from equisymbol.visual_dialogue import (
    diagram_reader as t,
    diagram_coupling as d,
    ink,
    picture_memory,
)
from research.ink_prediction import emit as fitted, learner, fit, study as h
from research.reading_field import study as machine
from research.visual_dialogue import common as c, prepare

from . import study as s, deck, series as r

KIND = "read-"
DIR = s.PRIVATE / "answers"
POSITIONS = 4096
SERVE = ("printed", "three", "crossed", "conventional")
LAYOUT = dict(zip(("printed", *r.CROSS, *r.TOGETHER), range(7), strict=True))
LAYOUT.update(dict(zip(r.OTHER, d.ORDER, strict=True)))


def model_seal(source, theory, trial, values):
    if len(values) != 3 or len(set(values)) != 3:
        raise ValueError("All three releases required")
    ms = s.read("sources", source)
    base = h.read("preflight", trial)
    proofs = c.read(s.path("proof"), theory)
    if proofs["count"] != 10:
        raise ValueError("Wrong proof release")
    for f, v in proofs["modules"].items():
        c.check(f, v["source"])
    models = {"original": {}}
    files = []
    for k, p in zip(h.TRAINED, values, strict=True):
        stage = "fit-" + k
        rec = h.read(stage, p)
        assert (rec["arm"], rec["initial"], rec["order"]) == (
            k,
            base["initial"],
            base["order"],
        )
        assert rec["bindings"][str(h.path("preflight"))] == trial
        path = c.check(fit.trained(k), rec["weights"])
        models[k] = rec
        files.extend([h.path(stage), path])
    assert len({models[k]["prefix"] for k in h.TRAINED}) == 1
    assert len({models[k]["weights"] for k in h.TRAINED}) == 3
    bindings = (
        ms["bindings"]
        | base["bindings"]
        | s.bind(
            s.path("sources"),
            s.path("proof"),
            h.path("preflight"),
            *(s.CODE / f for f in ("emit.py", "series.py")),
            *(h.R / f for f in ("fit.py", "emit.py", "learner.py")),
            c.M / "diagram_reader.py",
            c.M / "picture_memory.py",
            Path("research/reading_field/study.py"),
            *files,
            *proofs["modules"],
        )
    )
    return models, bindings


def materials(pin):
    rows = deck.roster(pin)
    data = list(deck.records())
    for x, item in zip(rows, data, strict=True):
        assert c.digest(item["image"]["bytes"]) == x["source"]
        assert c.digest(item["question"]) == x["question"]
        assert list(map(c.digest, item["options"])) == x["options"]
    return rows, data


def lines(choices, request, saved, view):
    if view == "typed":
        return d.lexical(request["question"], request["options"])
    j = LAYOUT[view]
    sheet = choices.sheet(deck.LAYOUTS[j])
    link = saved["panels"][j]
    if (
        list(sheet.image.size) != link["shape"]
        or list(map(list, sheet.boxes)) != link["boxes"]
        or ink.visual_hash(sheet.image) != link["pixels"]
    ):
        raise ValueError("The measured sheet changed")
    return sheet


def observation(anchors, requests):
    root = anchors["rgb"]
    ids = c.orjson.dumps([list(t.ids) for t in requests])
    grids = c.orjson.dumps([[x.grid for x in t.planes] for t in requests])
    return dict(
        rgb=root,
        tokens=c.digest(ids),
        grids=c.digest(grids),
        widths=[len(t.ids) for t in requests],
    )


def ceiling(items):
    if not items or len(items) > 4:
        raise ValueError("Empty batch or excessive fanout")
    size = picture_memory.boundary(items[0])
    if len(items) * (max(len(t.ids) for t in items) - size) > POSITIONS:
        raise ValueError("Requested too many question positions")
    if any(
        t.planes[0].length > d.BUDGET[0]
        or any(p.length > d.BUDGET[1] for p in t.planes[1:])
        for t in items
    ):
        raise ValueError("Unexpected spatial budget")


def deploy(reader, image, request, record):
    result = {}
    for method in SERVE:
        q = reader.select(image, request["question"], request["options"], method)
        identity = record["packets"][q.index]
        raw = deck.pack(q.answer)
        command = q.command.spelling()
        assert c.digest(raw) == identity["stream"] and d.ALPHABET[q.index] == command
        result[method] = dict(
            index=q.index,
            command=q.command.glyphs.fingerprint,
            stream=identity["stream"],
            scores=q.scores,
            cost=q.costs,
        )
    return result


def one_picture(reader, rows, data, arm, group, anchors):
    rgb, plan = group
    i, _ = next(j for j in plan if j[1] == r.PAIR)
    net = reader.model
    start = t.clock(net)
    image = ink.photo(data[i]["image"]["bytes"])
    if ink.visual_hash(image) != rgb:
        raise ValueError("Source image changed")
    page = d.plane(reader.proc, image)
    photo_time = t.clock(net) - start
    calls = []
    single = []
    bank = None
    for j, views in plan:
        before = t.clock(net)
        x = data[j]
        choices = d.Choices(x["question"], x["options"])
        requests = [
            d.build(reader.proc, page, lines(choices, x, rows[j], v)) for v in views
        ]
        ceiling(requests)
        layout = observation(rows[i], requests)
        appointed = t.clock(net)
        if bank is None:
            bank = picture_memory.PictureMemory(net, requests[0])
            prefix = t.clock(net) - appointed
        readings, cost = t.read(net, reader.code, requests, memory_bank=bank)
        calls.append(
            dict(
                row=j,
                views=views,
                measurements=readings,
                work=cost,
                setup=appointed - before,
                **layout,
            )
        )
        if j in anchors:
            fresh = []
            clocks = []
            for q in requests:
                baseline, timing = t.read(net, reader.code, [q])
                fresh.extend(baseline)
                clocks.append(timing)
            single.append(
                dict(row=j, views=views, measurements=fresh, costs=clocks, **layout)
            )
        del requests, readings
    assert bank is not None
    work = dict(
        cached_positions=bank.size,
        cache_bytes=bank.bytes,
        prefix=prefix,
        visual=page.length,
        setup=photo_time,
        width=page.grid,
    )
    web = {}
    if i in anchors and arm == "ink":
        web = deploy(reader, image, data[i], rows[i])
    return dict(
        row=i,
        rgb=rgb,
        calls=calls,
        single=single,
        work=work,
        standalone=web,
        wall=t.clock(net) - start,
    )


def folder(arm):
    if arm not in s.ARMS:
        raise ValueError("Unknown reader")
    return DIR / arm


def block(arm, j):
    return folder(arm) / f"diagram-{j:04d}.json"


def pack(stamp, entry):
    body = c.orjson.dumps([stamp, entry], option=c.orjson.OPT_SORT_KEYS)
    return dict(entry=entry, stamp=stamp, digest=c.digest(body))


def unpack(obj, stamp, rgb):
    if obj != pack(stamp, obj["entry"]) or rgb != obj["entry"]["rgb"]:
        raise ValueError("Different experiment or damaged diagram record")
    return obj["entry"]


def blocks(groups, arm, stamp, expected):
    if len(groups) != len(expected):
        raise ValueError("Incomplete outputs")
    for k, (rgb, _) in enumerate(groups):
        yield unpack(c.read(block(arm, k), expected[k]), stamp, rgb)


def scope(entries):
    tally = Counter()
    seconds = Counter()
    positions = Counter()
    estimates = Counter()
    highest = 0
    for x in entries:
        work = x["work"]
        seconds["prefix"] += work["prefix"]
        seconds["photos"] += work["setup"]
        tally["pages"] += 1
        positions["computed"] += work["cached_positions"]
        positions["visual"] += work["visual"]
        highest = max(highest, work["cache_bytes"])
        for batch in x["calls"]:
            tally["calls"] += 1
            tally["questions"] += len(batch["views"])
            item = batch["work"]
            positions["computed"] += item["positions"]
            positions["shared"] += item["reused"]
            positions["unpadded_full"] += sum(batch["widths"])
            positions["unpadded_suffix"] += sum(item["suffix"])
            positions["visual"] += item["visual"]
            positions["visual_full"] += (
                work["visual"] * len(item["suffix"]) + item["visual"]
            )
            seconds["prepare"] += batch["setup"]
            seconds["branch"] += item["wall"]
            seconds["branch_inference"] += item["forward"]
        tally["full_singletons"] += sum(len(q["views"]) for q in x["single"])
        tally["service_decisions"] += len(x["standalone"])
        for k, v in x["standalone"].items():
            estimates[k] += v["cost"]["decisions"]
    return dict(
        tally=dict(tally),
        seconds=dict(seconds),
        positions=dict(positions),
        standalone=dict(estimates),
        max_page_cache=highest,
    )


def issue(reader, arm, rows, raw, stamp):
    groups = r.schedule(rows, arm)
    anchors = set(r.check_rows(rows))
    assert len(anchors) == r.N_CHECK
    root = folder(arm)
    root.mkdir(exist_ok=True, parents=True, mode=0o700)
    files = []
    reused = []
    count = 0
    start = perf_counter()
    for k, group in enumerate(groups):
        f = block(arm, k)
        if f.exists():
            obj = unpack(c.read(f), stamp, group[0])
            sig = c.sha(f)
            reused.append(k)
        else:
            obj = one_picture(reader, rows, raw, arm, group, anchors)
            sig = c.save(f, pack(stamp, obj))
        files.append(sig)
        count += sum(len(x["views"]) for x in obj["calls"])
        if k in [0, 1, 15] or (k + 1) % 20 == 0:
            print(
                arm,
                k + 1,
                "of",
                len(groups),
                "states",
                count,
                "s",
                round(perf_counter() - start, 2),
                "MiB",
                torch.cuda.max_memory_allocated() >> 20,
                flush=True,
            )
    assert count == len(r.names(arm)) * s.N

    def all_captures():
        return blocks(groups, arm, stamp, files)

    report = scope(all_captures())
    assert report["tally"]["full_singletons"] == r.N_CHECK * len(r.names(arm))

    def records():
        yield from r.records(
            (b for x in all_captures() for b in x["calls"]), rows, arm, reader.code
        )

    ledger = root / "decisions.jsonl.gz"
    if ledger.exists():
        sig = c.sha(ledger)
        for saved, new in zip(c.consume(ledger, sig), records(), strict=True):
            if saved != c.orjson.loads(c.orjson.dumps(new)):
                raise ValueError("Changed output")
    else:
        sig = c.rows(ledger, records())
    return dict(
        ledger=sig,
        blocks=files,
        remeasured_elsewhere=reused,
        singletons=sorted(anchors),
        indices=reader.code.indices,
        **report,
    )


def main(arm, source, theory, trial, *releases):
    if arm not in s.ARMS:
        raise ValueError("Unknown reader")
    stage = KIND + arm
    tick = s.begin(stage, gpu=True)
    models, bindings = model_seal(source, theory, trial, releases)
    stamp = r.checksum(source, arm, bindings)
    rows, raw = materials(source)
    meta = {}
    with machine.restore(h.FOLDER, meta) as (model, proc):
        prepare.address(proc)
        learner.classifier(model)
        delta = fitted.activate(model, arm, models[arm])
        reader = t.Reader(model, proc)
        with delta.apply_to(model.model) if delta is not None else nullcontext():
            report = issue(reader, arm, rows, raw, stamp)
    s.publish(
        stage,
        tick,
        bindings,
        source=source,
        arm=arm,
        weights=models[arm].get("weights"),
        stamp=stamp,
        gpu=meta,
        **report,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
