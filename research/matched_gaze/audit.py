"""Repeat the assignment, recover the crops from their anonymous glyphs and verify every reply."""

from collections import Counter, defaultdict
from hashlib import sha256
import sys
from zipfile import ZipFile

import torch
from transformers import AutoProcessor

from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import ink
from radial.ilm.tokens import lexicon
from research.optimal_view import bench
from research.reading_field import material, emit as base, study as d
from research.reading_field.study import c, model as f
from research.visual_dialogue import responses
from . import series as s


def independent(items):
    """Find the next rank on this page without constructing the production sort."""
    ranks = defaultdict(dict)
    for i, r in enumerate(items):
        assert r["index"] == i
        key = "/".join(("reading-field", "1200415", r["rgb"], str(i)))
        ranks[r["rgb"]][i] = (sha256(key.encode()).digest(), i)
    selected = []
    for i, r in enumerate(items):
        group = ranks[r["rgb"]]
        after = [a for a in group.values() if a > group[i]]
        selected.append(min(after or group.values())[1])
    assert sorted(selected) == list(range(len(items)))
    return selected


def verify_crop(page, record, z):
    crop = page.crop(record["box"])
    data = z.read(record["packet"] + ".eqg")
    assert sha256(data).hexdigest() == record["packet"]
    carrier = Carrier.receive(lexicon(), data)
    assert not carrier.corrections and len(carrier.ink) == 1
    original = carrier.ink.cells[0].original()
    assert (
        crop.convert("RGBA").tobytes() == original.tobytes()
        and crop.size == original.size
    )
    assert ink.visual_hash(crop) == record["pixels"]
    return crop


def inspect(proc, item, raw, rows, choice, i, j, archives, returned, known):
    assert item["index"] == choice["index"] == i and choice["donor"] == j
    assert item["rgb"] == choice["rgb"] and item["id"] == choice["id"]
    assert choice["question"] == c.digest(item["question"])
    page = material.picture(raw)
    overview = f.plane(proc, page, f.OVERVIEW)
    counts = Counter()
    seen = {}
    assert set(choice["arms"]) == {"field", "variable"}
    for name in ("field", "variable"):
        own = rows[i][name]
        donated = rows[j][name]["region"]
        row = choice["arms"][name]
        assert row["crop"] == donated["packet"] and row["box"] == donated["box"]
        assert row["own"] == own["request"]
        crop = verify_crop(page, donated, archives[name])
        prompt = f.ask(proc, item["question"], overview, f.plane(proc, crop, f.ZOOM))
        assert row["request"] == base.checksum(prompt)
        assert len(prompt.ids) == row["prefix"]
        assert [list(f.shape(x)) for x in prompt.planes] == row["grid"]
        signature = (row["request"], tuple(row["box"]), row["crop"])
        if row["box"] == own["region"]["box"]:
            assert row["crop"] == own["region"]["packet"]
            assert row["request"] == row["own"]
            assert row["output"] == own["output"]
            expected = "intact"
        elif signature in seen:
            expected = seen[signature]
            assert row["output"] == choice["arms"][expected]["output"]
        else:
            expected = None
        assert expected == row["reuse"]
        seen[signature] = name
        counts[name + "-" + (expected or "computed")] += 1
        output = row["output"]
        assert output["limit"] == f.CAP
        responses.replay(returned, output, known)
    return counts


def run(pin):
    t = s.begin("verified")
    torch.set_num_threads(1)
    pins = s.bind() | c.pins([s.path("emit"), s.HERE / "audit.py"])
    record = s.read("emit", pin)
    inputs, prior, sigma, rows = s.lineage(record)
    assert len(rows) == d.TEST_COUNT == record["rows"]
    assert sigma == independent(inputs)
    assert record["order"] == c.digest(c.orjson.dumps(sigma))
    root, revision = d.folder("8b")
    assert revision == record["state"]["revision"]
    proc = AutoProcessor.from_pretrained(root, local_files_only=True)
    tally = Counter()
    known = set()
    with (
        ZipFile(s.PRIVATE / s.FILES[1]) as answers,
        ZipFile(base.location("8b") / base.FILES[1]) as fixed,
        ZipFile(bench.LOCATION / bench.FILES[1]) as variable,
    ):
        for i, ((item, raw), choice, expected, j) in enumerate(
            zip(
                material.originals(record["data"], "transfer"),
                rows,
                inputs,
                sigma,
                strict=True,
            )
        ):
            assert item == expected and item["rgb"] == inputs[j]["rgb"]
            tally.update(
                inspect(
                    proc,
                    item,
                    raw,
                    prior,
                    choice,
                    i,
                    j,
                    dict(field=fixed, variable=variable),
                    answers,
                    known,
                )
            )
            if (i + 1) % 100 == 0:
                print("verified", i + 1, len(known), flush=True)
        assert len(known) == len(answers.namelist()) == record["streams"]
        assert {h + ".eqg" for h in known} == set(answers.namelist())
    assert dict(tally) == record["tally"] and sum(tally.values()) == d.TEST_COUNT * 2
    s.publish(
        "verified",
        t,
        pins,
        dict(
            emit=pin,
            order=record["order"],
            questions=len(rows),
            streams=len(known),
            calls=dict(tally),
            returned=sum(tally.values()),
            singleton=sum(i == j for i, j in enumerate(sigma)),
        ),
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
