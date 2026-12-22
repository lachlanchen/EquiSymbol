"""All original, exchanged and erased decisions before any reference join."""

from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from equisymbol.visual_dialogue import binding_eyes as v, binding_readout as choose, ink
from research.glyph_reentry import emit as previous
from research.reading_field import study as gpu

from . import source, fit, study as s
from .study import c, pages

OUTPUT = "decisions.jsonl.gz"
VALUES = "contact.f32"
PIXELS = "original.zip"
FILES = (OUTPUT, VALUES, PIXELS)


def stimulus(eye, src):
    image = source.picture(src)
    q = eye.inquire(image)
    detail = dict(
        id=src["id"], picture=ink.visual_hash(image), boxes=q.boxes, count=q.count
    )
    return q, detail


def decide(readers, sheet, batch, photo, bank, fd):
    n = len(sheet.boxes)
    values = {}
    binding, parts = choose.select(readers["binding"], batch, n, inspect=True)
    winner = int(binding.argmax())
    values["binding"] = binding
    design = choose.detail(parts, winner)
    design["factors"] = [previous.store(fd, a) for a in parts]
    for mode in ("mean", "selection", "shuffle", "blind"):
        used = choose.erase(batch) if mode == "blind" else batch
        values[mode] = choose.select(readers[mode], used, n, mean=mode == "mean")
    values["metric"] = choose.select(readers["binding"], choose.metric(batch), n)
    area = np.prod(sheet.boxes[:, 2:] - sheet.boxes[:, :2], axis=1)
    results = {}
    for mode in s.MODES:
        if mode == "peak":
            j = 0
        elif mode == "large":
            j = int(area[:10].argmax())
        else:
            j = int(values[mode].argmax())
        letters = sheet.spell[j].tolist()
        text, stop = v.reading(letters)
        results[mode] = dict(
            index=j,
            spell=letters,
            reading=text,
            stop=stop,
            **bank.add(photo, sheet.boxes[j].tolist()),
        )
    return dict(
        arms=results,
        detail=design,
        scores={k: previous.store(fd, z) for k, z in sorted(values.items())},
    )


@torch.inference_mode()
def freeze(d, readers, eye, rows, device):
    stats = Counter()
    with ZipFile(pages.IMAGES) as photos, (d / VALUES).open("xb") as fd, ZipFile(
        d / PIXELS, "x"
    ) as archive:
        bank = previous.Bank(archive)

        def stream():
            for i, r in enumerate(rows):
                assert r["ordinal"] == i and r["donor"] == pages.donor(rows, i)
                photo = pages.member(photos, r)
                sheet = eye.inspect(photo)
                record = dict(
                    ordinal=i,
                    id=r["id"],
                    rgb=r["rgb"],
                    boxes=sheet.boxes.tolist(),
                    confidence=sheet.confidence.tolist(),
                    paths=sheet.spell.tolist(),
                    size=r["size"],
                    queries={},
                    views={},
                )
                batches = {}
                for view, index in (("intact", i), ("exchanged", r["donor"])):
                    q, record["queries"][view] = stimulus(eye, rows[index])
                    batches[view] = choose.request(sheet, q, device)
                batches["erased"] = choose.erase(batches["intact"])
                for view in s.VIEWS:
                    record["views"][view] = decide(
                        readers, sheet, batches[view], photo, bank, fd
                    )
                stats.update(
                    questions=1,
                    decisions=len(s.MODES) * len(s.VIEWS),
                    proposals=len(sheet.boxes),
                )
                if (i + 1) % 100 == 0:
                    print(i + 1, len(bank.seen), flush=True)
                yield record

        c.rows(d / OUTPUT, stream())
        stats["packets"] = len(bank.seen)
    assert stats["questions"] == 1584
    return dict(stats)


def main(pin):
    t = s.begin("emit", True)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    rows = s.inputs()
    b = s.bind(
        s.R / "emit.py",
        s.M / "binding_readout.py",
        s.optics.R / "emit.py",
        s.M / "print_location.py",
        "equisymbol/visible_reply.py",
        "radial/stream_folio.py",
        "radial/stream_exchange.py",
    )
    if any((s.W / f).exists() for f in FILES):
        raise FileExistsError("Existing responses")
    usage = {}
    with TemporaryDirectory(dir=s.W) as temp:
        with gpu.device(usage) as device:
            readers, r, keys = fit.read(pin, device)
            b = b | keys
            eyes = v.Optics.load(device=device)
            counts = freeze(Path(temp), readers, eyes, rows, device)
            torch.cuda.synchronize(device)
        c.verify(b)
        for name in FILES:
            (Path(temp) / name).rename(s.W / name)
    s.publish(
        "emit",
        t,
        b,
        gpu=usage,
        fit=pin,
        source=r["source"],
        files={k: c.sha(s.W / k) for k in FILES},
        counts=counts,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
