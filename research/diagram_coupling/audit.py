"""Validate all decisions, full-vs-branch controls and returned marks before grading."""

from collections import Counter
from functools import lru_cache
from io import BytesIO
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image

from equisymbol.visual_dialogue import (
    diagram_coupling as d,
    prompt,
    reading,
    ink,
    surface,
)
from research.reading_field import fetch
from research.visual_dialogue import common as c

from . import deck, series as r, study as s, emit as e


@lru_cache(maxsize=1024)
def shape(wh, limit):
    h, w = d.f.grid(wh, limit)
    return (1, 2 * h, 2 * w)


def packets(rows, raw):
    sizes = []
    with ZipFile(s.PANEL) as bank:
        assert len(bank.namelist()) == 8 * len(rows)
        for i, (item, entry) in enumerate(zip(rows, raw, strict=True)):
            page = ink.photo(entry["image"]["bytes"])
            assert ink.visual_hash(page) == item["rgb"]
            sizes.append(page.size)
            choices = d.Choices(entry["question"], entry["options"])
            positions = {}
            for j, part in enumerate(item["packets"]):
                data = bank.read(f"{i}/{j}.eqg")
                assert c.digest(data) == part["stream"]
                mark = reading.restore({"glyphs.eqg": data})
                assert (
                    mark.glyphs == choices.answer(j).glyphs
                    and mark.glyphs.fingerprint == part["glyphs"]
                )
                assert len(mark.glyphs) == part["letters"]
                buf = bank.read(f"{i}/{j}.png")
                assert c.digest(buf) == part["png"]
                with Image.open(BytesIO(buf)) as im:
                    assert (
                        ink.visual_hash(im)
                        == part["pixels"]
                        == ink.visual_hash(choices.plates[j])
                    )
                positions[j] = part["pixels"]
            for panel, layout in zip(item["panels"], deck.LAYOUTS, strict=True):
                sheet = choices.sheet(layout)
                assert (
                    ink.visual_hash(sheet.image) == panel["pixels"]
                    and list(sheet.image.size) == panel["shape"]
                )
                assert list(map(list, sheet.boxes)) == panel["boxes"]
                for j, target in positions.items():
                    assert ink.visual_hash(sheet.return_crop(j)) == target
    return sizes


def identity(tokenizer, size, cell, data, views):
    ids = []
    grids = []
    for v in views:
        grid = [shape(size, d.BUDGET[0])]
        if v == "typed":
            text = d.lexical(data["question"], data["options"])
        else:
            text = d.ROLE
            k = e.LAYOUT[v]
            grid.append(shape(tuple(cell["panels"][k]["shape"]), d.BUDGET[1]))
        lengths = [h * w // 4 for _, h, w in grid]
        ids.append(prompt.script(tokenizer, [None] * len(grid) + [text], lengths))
        grids.append(grid)
    return dict(
        tokens=c.digest(c.orjson.dumps(ids)),
        grids=c.digest(c.orjson.dumps(grids)),
        widths=list(map(len, ids)),
    )


def costs(duration):
    return (
        all(duration[k] >= 0 for k in ("wall", "forward"))
        and duration["wall"] >= duration["forward"]
    )


def alignment(views):
    return dict(zip(views["views"], views["measurements"], strict=True))


class Evidence:
    def __init__(self, code):
        self.code = code
        self.path = lru_cache(maxsize=16384)(self._digest)
        self.count = 0
        self.free = 0

    def _digest(self, addr):
        p = surface.Surface(self.code.root)
        logits = np.full(p.index.stops[-1] + 1, -np.inf)
        logits[addr] = 1.0
        assert p.step(logits) == addr
        return p.book.render(p.path).fingerprint, p.path[0].boundary

    def check(self, z):
        self.count += 1
        scores = np.array(z["utilities"], float)
        assert scores.shape == (4,) and np.isfinite(scores).all()
        event = int(scores.argmax())
        raw = z["raw"]
        assert (z["raw_ink"], z["boundary"]) == self.path(raw)
        assert int(z["raw_ties"]) >= 1 and np.isfinite(z["raw_score"])
        assert z["raw_score"] >= max(scores)
        assert (
            z["command"] == event
            and z["command_ink"] == self.code.basis[event][1].fingerprint
        )
        assert z["raw_legal"] == (raw in self.code.indices)
        if z["raw_legal"]:
            self.free += 1
            assert raw == self.code.indices[event] and z["raw_score"] == scores[event]
            assert z["raw_ink"] == z["command_ink"]


def replay(group, entry, rows, raw, sizes, anchors, tokenizer, proof):
    rgb, plan = group
    index = entry["row"]
    assert rows[index]["rgb"] == entry["rgb"] == rgb
    page_size = sizes[index]
    assert tuple(entry["work"]["width"]) == shape(page_size, d.BUDGET[0])
    for batch, (i, states) in zip(entry["calls"], plan, strict=True):
        assert (
            batch["rgb"] == rgb
            and i == batch["row"]
            and tuple(batch["views"]) == states
        )
        expected = identity(tokenizer, page_size, rows[i], raw[i], states)
        assert all(expected[k] == batch[k] for k in expected)
        for obs in batch["measurements"]:
            proof.check(obs)
        work = batch["work"]
        use = entry["work"]["cached_positions"]
        assert all(
            j + use == n
            for j, n in zip(work["suffix"], expected["widths"], strict=True)
        )
        assert work["reused"] == use * len(states) and len(
            batch["measurements"]
        ) == work["decisions"] == len(states)
        assert work["positions"] == max(work["suffix"]) * len(states) and costs(work)
    calls = [x for x in entry["calls"] if x["row"] in anchors]
    for batch, fresh in zip(calls, entry["single"], strict=True):
        assert all(
            fresh[k] == batch[k]
            for k in ("row", "views", "tokens", "widths", "grids", "rgb")
        )
        for obs, clock in zip(fresh["measurements"], fresh["costs"], strict=True):
            proof.check(obs)
            assert costs(clock) and clock["decisions"] == 1 and not clock["reused"]


def compare(left, right):
    assert left.keys() == right.keys()
    changes = sum(left[v]["command"] != right[v]["command"] for v in left)
    free = sum(left[v]["raw"] != right[v]["raw"] for v in left)
    err = max(
        float(np.abs(np.asarray(left[v]["utilities"]) - right[v]["utilities"]).max())
        for v in left
    )
    return dict(
        questions=len(left), changed=changes, free_changed=free, max_logit_error=err
    )


def median(x):
    return float(np.median(x))


def costreports(times):
    return {
        name: dict(n=len(data), median_s=median(data), sum_s=sum(data))
        for name, data in times.items()
        if data
    }


def close_one(reader, arm, rows, raw, sizes, tokenizer, code):
    anchors = r.check_rows(rows)
    assert anchors == reader["singletons"] and tuple(reader["indices"]) == code.indices
    groups = r.schedule(rows, arm)
    proof = Evidence(code)
    normal = 0
    earlier = {}
    fresh = {}
    served = {}
    singletons = []
    for group, item in zip(
        groups, e.blocks(groups, arm, reader["stamp"], reader["blocks"]), strict=True
    ):
        replay(group, item, rows, raw, sizes, set(anchors), tokenizer, proof)
        for part in item["calls"]:
            i = part["row"]
            normal += len(part["views"])
            if i in anchors:
                earlier.setdefault(i, {}).update(alignment(part))
        for batch in item["single"]:
            fresh.setdefault(batch["row"], {}).update(alignment(batch))
            singletons.extend(z["wall"] for z in batch["costs"])
        if item["standalone"]:
            assert arm == "ink" and item["row"] in anchors
            served[item["row"]] = item["standalone"]
    assert len(anchors) == len(earlier) == len(fresh) == r.N_CHECK
    assert normal == s.N * len(r.names(arm))
    assert proof.count == normal + len(anchors) * len(r.names(arm))
    assert len(served) == (len(anchors) if arm == "ink" else 0)
    trials = [compare(earlier[i], fresh[i]) for i in anchors]
    differences = Counter()
    clocks = {k: [] for k in e.SERVE}
    outputs = {}
    events = 0
    for j in anchors:
        left = r.resolve(earlier[j], arm, code, rows[j])
        right = r.resolve(fresh[j], arm, code, rows[j])
        for tag, answer in left.items():
            differences["full/" + tag] += int(answer["index"] != right[tag]["index"])
        if j in served:
            for key, run in served[j].items():
                tag = key if key != "three" else "omit3"
                idx = run["index"]
                assert run["command"] == code.basis[idx][1].fingerprint
                assert run["stream"] == rows[j]["packets"][idx]["stream"]
                assert idx == int(np.argmax(run["scores"]))
                differences["service/" + tag] += int(idx != left[tag]["index"])
                clocks[key].append(run["cost"]["total"])
                events += run["cost"]["decisions"]
        outputs[str(j)] = dict(
            cached={k: v["index"] for k, v in left.items()},
            full={k: v["index"] for k, v in right.items()},
            cli={k: v["index"] for k, v in served.get(j, {}).items()},
        )
    assert events == sum(reader["standalone"].values())
    expected = r.records(
        (
            p
            for img in e.blocks(groups, arm, reader["stamp"], reader["blocks"])
            for p in img["calls"]
        ),
        rows,
        arm,
        code,
    )
    path = e.folder(arm) / "decisions.jsonl.gz"
    n = 0
    for j, (obs, item) in enumerate(
        zip(c.consume(path, reader["ledger"]), expected, strict=True)
    ):
        assert obs == c.orjson.loads(c.orjson.dumps(item)) and obs["row"] == j
        n += 1
    assert n == len(rows)
    return dict(
        arm=arm,
        rows=n,
        observations=normal,
        singletons=len(singletons),
        total=proof.count,
        free_legal=proof.free,
        decisions=sum(len(r.views(arm)) for _ in rows),
        max_logit_error=max(x["max_logit_error"] for x in trials),
        command_changes=sum(x["changed"] for x in trials),
        free_changes=sum(x["free_changed"] for x in trials),
        option_changes=dict(differences),
        times=costreports(clocks | {"singleton": singletons}),
        control=outputs,
    )


def releases(pins):
    if len(pins) != len(s.ARMS) or set(pins) != set(s.ARMS):
        raise ValueError("Need four authenticated releases")
    files = {}
    items = {}
    for arm in s.ARMS:
        stage = e.KIND + arm
        obj = s.read(stage, pins[arm])
        if obj["arm"] != arm or obj["stamp"] != r.checksum(
            obj["source"], arm, obj["bindings"]
        ):
            raise ValueError("Changed study")
        files[str(s.path(stage))] = pins[arm]
        items[arm] = obj
    first = items[s.ARMS[0]]
    assert all(
        a["bindings"] == first["bindings"] and a["source"] == first["source"]
        for a in items.values()
    )
    return items, first["bindings"] | files


def main(*values):
    from transformers import AutoTokenizer

    stage = "sealed"
    tick = s.begin(stage)
    pins = dict(zip(s.ARMS, values, strict=True))
    items, bindings = releases(pins)
    source = items["ink"]["source"]
    rows, raw = e.materials(source)
    sizes = packets(rows, raw)
    tokenizer = AutoTokenizer.from_pretrained(fetch.SOURCE, local_files_only=True)
    code = d.Code(tokenizer)
    assert code.indices == (32, 33, 34, 35)
    report = {}
    for arm in s.ARMS:
        report[arm] = close_one(items[arm], arm, rows, raw, sizes, tokenizer, code)
        print(
            arm, report[arm]["observations"], report[arm]["option_changes"], flush=True
        )
    count = sum(r["observations"] for r in report.values())
    assert count == s.N * 18 == 55584
    s.publish(
        stage,
        tick,
        bindings | c.pins([s.CODE / "audit.py"]),
        source=source,
        arms=pins,
        checked=report,
        measurements=count,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
