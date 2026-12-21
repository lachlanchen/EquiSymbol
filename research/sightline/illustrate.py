"""Expose two spatial readers on a public article page, separately from the product."""

from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from equisymbol import sightline
from equisymbol.visual_dialogue import reading_field as f
from equisymbol.visual_dialogue.sightline import Reader
from research.follow_ink import machine
from research.visual_dialogue import common as c
from .desk import OUT, ARTICLE, dependencies

MODES = ("whole", "full1280", "full2560", "field", "variable")


def prompts(pin):
    note = c.check(OUT / "illustration.md", pin)
    queries = re.findall(r"^([1-4])\. (.+\?)$", note.read_text(), flags=re.MULTILINE)
    if [x[0] for x in queries] != list("1234"):
        raise ValueError("Incorrect public prompts")
    return queries


def answer(reader, query, page, name, directory):
    start = machine.now()
    reply = reader.read(query, page=page, document=True, mode=name)
    duration = machine.now() - start
    card, files = reply.export()
    assert card["mode"] == name and reply.limit == f.CAP
    assert card["text"] == reply.answer.text
    assert reply.answer.displayed.payload == files["answer.eqg"]
    folder = directory / name
    folder.mkdir()
    for fpath in ("answer.png", "answer.eqg"):
        (folder / fpath).write_bytes(files[fpath])
    value = card["region"]
    if value is not None:
        assert reply.gaze.glyph.unidentified
        crop = page.picture().crop(value["box"])
        assert (
            reply.gaze.crop.size == crop.size
            and reply.gaze.crop.tobytes() == crop.tobytes()
        )
        for fp in ("region.png", "region.eqg"):
            (folder / fp).write_bytes(files[fp])
        with Image.open(folder / "region.png") as pix:
            assert pix.convert("RGB").tobytes() == crop.tobytes()
    file_pins = {x.name: c.sha(x) for x in folder.iterdir()}
    return dict(
        reply=reply.answer.record(),
        complete=card["complete"],
        duration_s=duration,
        grids=reply.grids,
        files=file_pins,
        region=value,
    )


def main(plan, training, graded, variable):
    tests = prompts(plan)
    source = c.check(OUT / "article.png", ARTICLE)
    field = OUT.parent / "reading-field"
    fit = c.read(field / "fit-8b.json", training)
    fixed = field / "result.json"
    other = OUT.parent / "optimal-view" / "result.json"
    c.check(fixed, graded)
    c.check(other, variable)
    weights = c.check("models/glyph-stream/reading-field/8b.safetensors", fit["tables"])
    pins = dependencies() | c.pins(
        [
            OUT / "illustration.md",
            field / "fit-8b.json",
            fixed,
            other,
            weights,
            "research/sightline/illustrate.py",
            "equisymbol/optimal_view.py",
        ]
    )
    artifact = OUT / "tables.json"
    dest = OUT / "tables"
    if artifact.exists() or dest.exists():
        raise FileExistsError(dest)
    start = perf_counter()
    first = machine.sample(0)
    with sightline.opened("0") as original, TemporaryDirectory(dir=OUT) as tmp:
        root = Path(tmp) / "tables"
        table = f.parameters(weights, "8b", original.net.device)["field"]
        assert table.numel() == 2304
        sizes = original.about["components"] | {"location": table.numel()}
        about = dict(
            original.about,
            spatial=fit["tables"],
            components=sizes,
            parameters=sum(sizes.values()),
        )
        reader = Reader(
            original.net,
            original.proc,
            about,
            eye=original.camera.eye,
            field=table,
            approved=MODES[-2:],
        )
        ready = machine.now()
        page = reader.inspect(source.read_bytes())
        with Image.open(source) as pix:
            assert pix.convert("RGB").tobytes() == page.picture().tobytes()
        data = []
        for key, query in tests:
            folder = root / key
            folder.mkdir(parents=True)
            row = {name: answer(reader, query, page, name, folder) for name in MODES}
            for m in MODES[:-2]:
                assert row[m]["region"] is None
            assert np.array_equal(
                *(row[m]["region"]["probability"] for m in MODES[-2:])
            )
            print("prompt", key, "all views and pixel addresses checked", flush=True)
            data.append(dict(prompt=query, arms=row))
        c.verify(pins)
        end = machine.now()
        last = machine.sample(0)
        obj = dict(
            bindings=pins,
            rows=data,
            model=reader.about,
            source=ARTICLE,
            restore_s=ready - start,
            seconds=end - ready,
            peak=torch.cuda.max_memory_allocated(),
            samples=[first, last],
            joules=machine.consumed(first, last),
        )
        root.rename(dest)
        print(c.save(artifact, obj))


if __name__ == "__main__":
    main(*sys.argv[1:])
