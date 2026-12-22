"""All native replies across seeds. Only the photograph and the question enter the reader."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys
import cv2
import numpy as np
import torch
from equisymbol.visual_dialogue import binding_eyes as vision, binding_readout
from research.word_binding import emit as predecessor
from research.reading_field import study as gpu
from research.glyph_reentry import emit as crop
from . import study as s, fit
from .study import c, base, model as net

OUTPUT = "answers.jsonl.gz"
VALUES = "scores.f32"
PIXELS = "answers.zip"
FILES = (OUTPUT, VALUES, PIXELS)
LABELS = tuple(f"{seed}/{arm}" for seed in s.SEEDS for arm in s.ALL)


def decisions(models, batches, field):
    mark = batches["intact"]
    values = {}
    a = net.coverage(mark[0][..., net.prior.VISUAL : net.prior.VISUAL + 4].float())
    extras = {k: net.project(field, a, k).half().float() for k in net.ARMS}
    extras["rotated"] = net.project(field.flip(1), a, "separation").half().float()
    for seed in s.SEEDS:
        for arm in s.ALL:
            model = models[seed][arm if arm in net.ARMS else "separation"]
            batch = batches.get(arm, mark)
            flag = extras.get(arm, extras["separation"])
            values[f"{seed}/{arm}"] = model(*batch, flag)[0]
    assert tuple(values) == LABELS
    scores = torch.stack(list(values.values()))
    n = int(mark[2].item())
    valid = scores[:, :n].cpu().numpy()
    if not torch.isneginf(scores[:, n:]).all().item() or not np.isfinite(valid).all():
        raise ArithmeticError("Check valid proposals")
    return valid


def answers(matrix, sheet, photo, bank):
    result = {}
    seen = {}
    for k, score in zip(LABELS, matrix, strict=True):
        j = int(score.argmax())
        if j not in seen:
            spell = sheet.spell[j].tolist()
            text, stop = vision.reading(spell)
            seen[j] = dict(
                index=j,
                spell=spell,
                reading=text,
                stop=stop,
                **bank.add(photo, sheet.boxes[j].tolist()),
            )
        result[k] = seen[j]
    return result


@torch.inference_mode()
def collect(folder, models, eye, networks, rows, device):
    stats = Counter()
    with ZipFile(base.pages.IMAGES) as images, (folder / VALUES).open(
        "xb"
    ) as stream, ZipFile(folder / PIXELS, "x") as archive:
        bank = crop.Bank(archive)

        def records():
            for i, src in enumerate(rows):
                assert src["ordinal"] == i and src["donor"] == base.pages.donor(rows, i)
                photo = base.pages.member(images, src)
                sheet = eye.inspect(photo)
                field = net.grid(networks, net.image(photo)[None])
                batches = {}
                queries = {}
                for name, j in (("intact", i), ("exchanged", src["donor"])):
                    prompt, queries[name] = predecessor.stimulus(eye, rows[j])
                    batches[name] = binding_readout.request(sheet, prompt, device)
                batches["erased"] = binding_readout.erase(batches["intact"])
                score = decisions(models, batches, field)
                out = answers(score, sheet, photo, bank)
                stats.update(
                    questions=1, decisions=len(out), proposals=len(sheet.boxes)
                )
                if (i + 1) % 100 == 0:
                    print("pictured questions", i + 1, len(bank.seen), flush=True)
                yield dict(
                    ordinal=i,
                    id=src["id"],
                    rgb=src["rgb"],
                    size=src["size"],
                    boxes=sheet.boxes.tolist(),
                    confidence=sheet.confidence.tolist(),
                    paths=sheet.spell.tolist(),
                    queries=queries,
                    scores=crop.store(stream, score),
                    arms=out,
                )

        c.rows(folder / OUTPUT, records())
        stats["packets"] = len(bank.seen)
    assert stats["questions"] == 1584 and stats["decisions"] == 1584 * len(LABELS)
    return dict(stats)


def main(pin):
    t = s.start("emit", True)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    rows = base.inputs()
    b = s.bind(
        s.R / "emit.py",
        s.R / "fit.py",
        base.R / "emit.py",
        base.optics.R / "emit.py",
        base.M / "binding_readout.py",
        base.M / "print_location.py",
        "equisymbol/visible_reply.py",
        "radial/stream_folio.py",
        "radial/stream_exchange.py",
    )
    if any((s.W / f).exists() for f in FILES):
        raise FileExistsError("Retain prior outputs")
    cost = {}
    with TemporaryDirectory(dir=s.W) as tmp:
        with gpu.device(cost) as device:
            models, details, keys = fit.restore(pin, device)
            b |= keys
            eyes = vision.Optics.load(device=device)
            exterior = net.load(device)
            counts = collect(Path(tmp), models, eyes, exterior, rows, device)
            torch.cuda.synchronize(device)
        c.verify(b)
        for f in FILES:
            (Path(tmp) / f).rename(s.W / f)
    s.publish(
        "emit",
        t,
        b,
        fit=pin,
        gpu=cost,
        files={f: c.sha(s.W / f) for f in FILES},
        scene=net.FILES,
        counts=counts,
        order=list(LABELS),
        seeds=list(s.SEEDS),
        weights={
            seed + "/" + a: v["sha"]
            for seed, items in details["fits"].items()
            for a, v in items.items()
        },
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
