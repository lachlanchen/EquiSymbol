"""Free replies to a full surface and its two independent visual components."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from zipfile import ZipFile

import torch

from equisymbol.visual_dialogue import ink, layout, network, prompt
from research.visual_dialogue import (
    common as c,
    capture,
    prepare,
    device,
    fit,
    responses,
)
from . import source as s

CODE = s.R / "write.py"
ARMS = ("predict", "untouched")
VIEWS = layout.LAYERS
FILES = ("answers.jsonl.gz", "pictures.zip", "batches.jsonl.gz")


def addresses(arm):
    if arm not in ARMS:
        raise ValueError("Unregistered writer")
    return s.E / (arm + ".json"), s.W / arm


def inputs(pin, outputs):
    src, rows, z = s.release(pin)
    freeze = c.closed("freeze.json", outputs)
    assert src["panel"] == freeze["panel"]
    for arm in c.ARMS:
        capture.open_files(arm, freeze["arms"][arm])
    updates = {
        "predict": fit.check_arm(
            "predict", freeze["bindings"][str(c.E / "predict.json")]
        )
    }
    bind = {
        **freeze["bindings"],
        **src["bindings"],
        **c.pins([CODE]),
        str(c.E / "freeze.json"): outputs,
        str(s.E / "streams.json"): pin,
    }
    return bind, {a["source"]: a for a in rows}, z, freeze, updates


def plan(turns):
    pairs = []
    for i, t in enumerate(turns):
        if t["task"] in ("reading", "book"):
            v = t["variants"]["photograph"]
            pairs.append((t["task"], len(v["ids"]), i))
    groups = []
    group = []
    for task, n, i in sorted(pairs):
        if group and (
            len(group) == 8
            or turns[group[0]]["task"] != task
            or (len(group) + 1) * n > 4096
        ):
            groups.append(group)
            group = []
        group.append(i)
    if group:
        groups.append(group)
    assert sum(map(len, groups)) == 640
    return groups


def position_digest(trunk, queries):
    args, _, _ = prompt.batch(trunk, queries, device="cpu", pad_left=True)
    layers = {
        k: c.digest(a.contiguous().numpy().tobytes())
        for k, a in args.items()
        if k != "pixel_values"
    }
    return c.digest(c.orjson.dumps(layers, option=c.orjson.OPT_SORT_KEYS))


def compare_inputs(proc, view, receiver, query, z, meta):
    q = receiver["question_rgb"]
    source = receiver["page_rgb"]
    im = s.recover(z, source).render(view)
    ask = s.recover(z, q).render()
    before = ink.visual_hash(ask)
    now = ink.visual_hash(im)
    assert before == q and now == (
        source if view == "complete" else meta[source]["layers"][view]
    )
    page = prompt.Plane.prepare(proc, im, prompt.PAGE)
    question = prompt.Plane.prepare(proc, ask, prompt.ASK)
    template = prompt.script(
        proc.tokenizer, prompt.roles(None, True, True), [page.length, question.length]
    )
    assert (
        template == query.ids
        and page.grid == query.planes[0].grid
        and question.grid == query.planes[1].grid
    )
    assert torch.equal(question.values, query.planes[1].values)
    if view == "complete":
        assert torch.equal(page.values, query.planes[0].values)
    return prompt.Prompt(template, (page, question)), now


def write(trunk, delta, cache, roster, z, meta, folder):
    proc = prepare.processor()
    plan_rows = plan(cache.turns)
    data = []
    batch = []
    bank = set()
    with ZipFile(folder / FILES[1], "w") as archive:
        for j, group in enumerate(plan_rows):
            title = cache.turns[group[0]]["task"]
            limit = responses.LIMITS[title]
            originals = [
                cache.prompt(cache.turns[i]["variants"]["photograph"]) for i in group
            ]
            identifier = position_digest(trunk, originals)
            for view in VIEWS:
                start = device.tick()
                calls = [
                    compare_inputs(proc, view, roster[i], prior, z, meta)
                    for i, prior in zip(group, originals, strict=True)
                ]
                queries, addresses = zip(*calls, strict=True)
                assert position_digest(trunk, queries) == identifier
                begin = device.tick()
                written = network.generate(trunk, queries, delta, limit=limit)
                end = device.tick()
                for i, image, a in zip(group, addresses, written, strict=True):
                    data.append(
                        dict(
                            row=i,
                            id=roster[i]["id"],
                            layer=view,
                            group=j,
                            page=image,
                            question=roster[i]["question_rgb"],
                            position=identifier,
                            limit=limit,
                            **responses.archive(archive, bank, a),
                        )
                    )
                batch.append(
                    dict(
                        group=j,
                        layer=view,
                        count=len(group),
                        position=identifier,
                        limit=limit,
                        decisions=sum(len(r.feedback) for r in written),
                        prepare_s=begin - start,
                        generator_s=end - begin,
                        archive_s=device.tick() - end,
                    )
                )
            if j % 8 == 0:
                print("layer", j + 1, len(plan_rows), len(data), len(bank), flush=True)
    assert len(data) == 1920
    c.rows(folder / FILES[0], data)
    c.rows(folder / FILES[2], batch)
    return dict(
        cases=len(data),
        packets=len(bank),
        batches=len(batch),
        files={k: c.sha(folder / k) for k in FILES},
        generator_s=sum(b["generator_s"] for b in batch),
        decisions=sum(b["decisions"] for b in batch),
        order=c.digest(c.orjson.dumps(plan_rows)),
    )


def run(arm, pin, outputs):
    clock = c.start()
    dest, folder = addresses(arm)
    if dest.exists() or folder.exists():
        raise FileExistsError(folder)
    bind, meta, path, freeze, info = inputs(pin, outputs)
    roster = c.roster(freeze["panel"])
    gpu = {}
    with prepare.Planes("panel", freeze["planes"]) as cache, TemporaryDirectory(
        dir=s.W
    ) as work:
        pending = Path(work) / arm
        pending.mkdir()
        with device.open_reader(gpu) as trunk, ZipFile(path) as z:
            branch = capture.activate(trunk, arm, info)
            report = write(trunk, branch, cache, roster, z, meta, pending)
        assert gpu["base"] == info["predict"]["gpu"]["base"]
        c.verify(bind)
        pending.rename(folder)
    report.update(
        bindings=bind,
        arm=arm,
        streams=pin,
        original=outputs,
        gpu=gpu,
        cost=c.cost(clock),
    )
    print("written", arm, c.save(dest, report), flush=True)


def verify(arm, key):
    dest, folder = addresses(arm)
    record = c.read(dest, key)
    assert (
        record["arm"] == arm
        and record["cases"] == 1920
        and set(record["files"]) == set(FILES)
    )
    c.verify(record["bindings"])
    for name, k in record["files"].items():
        c.check(folder / name, k)
    return record, folder


def read(meta, folder):
    return list(c.consume(folder / FILES[0], meta["files"][FILES[0]]))


def validate(meta, folder, groups, cases, index):
    assert meta["order"] == c.digest(c.orjson.dumps(groups))
    with ZipFile(folder / FILES[1]) as z:
        values = iter(read(meta, folder))
        batches = iter(c.consume(folder / FILES[2], meta["files"][FILES[2]]))
        seen = set()
        stops = Counter()
        for j, group in enumerate(groups):
            positions = set()
            for view in VIEWS:
                b = next(batches)
                assert (j, len(group), view) == (b["group"], b["count"], b["layer"])
                positions.add(b["position"])
                count = 0
                for i in group:
                    row = next(values)
                    case = cases[i]
                    src = case["page_rgb"]
                    assert row["position"] == b["position"]
                    assert (
                        row["row"],
                        row["id"],
                        row["question"],
                        row["group"],
                        row["layer"],
                    ) == (i, case["id"], case["question_rgb"], j, view)
                    assert row["page"] == (
                        src if view == "complete" else index[src]["layers"][view]
                    )
                    assert row["limit"] == responses.LIMITS[case["task"]] == b["limit"]
                    ans = responses.replay(z, row, seen)
                    count += len(ans.feedback)
                    stops[ans.stop] += 1
                assert count == b["decisions"]
            assert len(positions) == 1
        assert next(batches, None) is None and next(values, None) is None
        assert len(seen) == len(z.infolist()) == meta["packets"]
    return stops


def seal(pin, outputs, *pins):
    clock = c.start()
    bind, meta, _, freeze, _ = inputs(pin, outputs)
    roster = c.roster(freeze["panel"])
    arms = dict(zip(ARMS, pins, strict=True))
    with prepare.Planes("panel", freeze["planes"]) as cache:
        groups = plan(cache.turns)
    checks = {}
    for arm, h in arms.items():
        m, folder = verify(arm, h)
        assert m["bindings"] == bind
        checks[arm] = validate(m, folder, groups, roster, meta)
    for arm, h in arms.items():
        bind[str(addresses(arm)[0])] = h
    print(
        "sealed",
        c.save(
            s.E / "freeze.json",
            dict(
                bindings=bind,
                arms=arms,
                stops=checks,
                streams=pin,
                original=outputs,
                panel=freeze["panel"],
                cost=c.cost(clock),
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        seal(*sys.argv[2:])
    else:
        run(*sys.argv[1:])
