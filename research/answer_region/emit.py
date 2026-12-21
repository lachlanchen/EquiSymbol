"""Produce all responses and region hypotheses before reading any validation mask."""

from time import perf_counter
from zipfile import ZipFile
import sys

import numpy as np
from PIL import Image
from equisymbol.visual_dialogue import answer_region as r, ink, ink_writer
from research.ink_prediction import study as prior
from research.visual_dialogue import common as c, responses
from . import writer, source, study as s, fetch

PART = 32
ARMS = r.ARMS + ("cut",)
CALLS = s.FRAMES + s.INTERVENTIONS
LIMIT = 32


def name(first):
    return f"output-{first:04d}"


def decision(pred, size):
    mask = pred.mask
    pixel = r.expand(mask, size)
    return dict(
        mask=np.packbits(mask).tobytes().hex(),
        pixel=c.digest(pixel.tobytes()),
        fraction=float(pixel.mean()),
        selected=int(mask.sum()),
        uncertain=int(pred.ambiguous.sum()),
        residual=pred.residual,
        rounding=float(pred.rounding),
    )


def infer(x, grid, size, params):
    out = {}
    used = None
    for key in ARMS:
        arm = r.MAIN if key == "cut" else key
        pred = r.solve(x, grid, params[arm], arm, cut=(key == "cut"))
        out[key] = decision(pred, size)
        if key == r.MAIN:
            used = r.expand(pred.mask, size)
    return used, out


def altered(pic, selected, translate):
    if selected.dtype != np.bool_ or selected.shape != pic.size[::-1]:
        raise ValueError("Invalid removal")
    h, w = selected.shape
    use = np.roll(selected, (h // 2, w // 2), axis=(0, 1)) if translate else selected
    arr = np.asarray(pic.convert("RGB")).copy()
    arr[use] = 127
    return Image.fromarray(arr), int((use & selected).sum())


def sequence(x):
    return s.FRAMES + s.INTERVENTIONS if x["inspect"] else s.FRAMES


def camera(req):
    return dict(
        ids=c.digest(np.asarray(req.ids, "<i4").tobytes()),
        n=len(req.ids),
        images=[
            dict(
                grid=list(k.grid),
                raw=c.digest(
                    k.values.float().cpu().numpy().astype("<f4", copy=False).tobytes()
                ),
            )
            for k in req.planes
        ],
    )


def run(reader, params, folder, packets, seen, rows, i, images):
    rec = rows[i]
    photo = source.photo(images, rec)
    grid = tuple(rec["grid"])
    variant = {}
    selected = None
    for view in sequence(rec):
        start = perf_counter()
        picture = photo
        overlap = None
        if view in ("translated", "erased"):
            picture, overlap = altered(photo, selected, view == "translated")
        j = rec["donor"] if view == "exchanged" else i
        question = source.question(rows[j]["question"])
        if view != "typed" and ink.visual_hash(question.picture()) != rows[j]["print"]:
            raise ValueError("Question changed")
        request = r.request(reader.proc, picture, question, typed=(view == "typed"))
        input_done = perf_counter()
        if view in s.FRAMES:
            answer, signals, hw = r.scan(reader.net, request, limit=LIMIT)
            if hw != grid:
                raise ValueError("Site layout changed")
        else:
            (answer,) = ink_writer.write(reader.net, [request], limit=LIMIT)
        reply_done = perf_counter()
        row = {}
        if view in s.FRAMES:
            mask, decision_table = infer(signals, grid, photo.size, params)
            if view == "intact":
                selected = mask
            output = perf_counter()
            raw = signals.astype("<f2", copy=False).tobytes()
            row.update(
                offset=folder.tell(), observation=c.digest(raw), regions=decision_table
            )
            if folder.write(raw) != len(raw):
                raise IOError("Short optical write")
        else:
            output = reply_done
        elapsed = dict(
            input=input_done - start,
            reply=reply_done - input_done,
            region=output - reply_done,
            total=output - start,
        )
        payload = responses.archive(packets, seen, answer)
        variant[view] = dict(
            **payload,
            limit=LIMIT,
            **row,
            question=j,
            rgb=ink.visual_hash(picture),
            overlap=overlap,
            camera=camera(request),
            seconds=elapsed,
        )
    return dict(
        ordinal=i, rgb=rec["rgb"], print=rec["print"], grid=list(grid), views=variant
    )


def part(reader, params, rows, first, images, pin):
    label = name(first)
    gate = s.W / (label + ".json")
    if gate.exists():
        ready = c.read(gate)
        if (
            ready["fit"] != pin
            or ready["first"] != first
            or ready["code"] != c.sha(__file__)
        ):
            raise ValueError("New emission configuration")
        s.verify(ready["files"])
        return ready
    path = s.W / (label + ".bin")
    bundle = s.W / (label + ".zip")
    ledger = s.W / (label + ".jsonl.gz")
    seen = set()
    results = []
    with path.open("xb") as f, ZipFile(bundle, "x") as archive:
        for i in range(first, min(first + PART, len(rows))):
            results.append(run(reader, params, f, archive, seen, rows, i, images))
    c.rows(ledger, results)
    item = dict(
        first=first,
        files=s.files([p.name for p in (path, bundle, ledger)]),
        code=c.sha(__file__),
        fit=pin,
        photos=len(results),
        calls=sum(len(x["views"]) for x in results),
        packets=len(seen),
    )
    c.save(gate, item)
    return item


def main(pin):
    start = s.start("emit", gpu=True)
    trained = s.read("fit", pin)
    original, _, rows = source.sources(trained["source"])
    source.edition(original["edition"], ["val"])
    coeff = r.coefficients(c.check(s.WEIGHT, trained["weights"]))
    bound = s.bind(
        "emit",
        s.path("fit"),
        s.path("source"),
        s.WEIGHT,
        s.R / "source.py",
        prior.path("fit-ink"),
        s.R / "writer.py",
        *s.NET,
        c.R / "responses.py",
    )
    allparts = []
    meta = {}
    with writer.opened(meta, trained["ink"]) as reader, ZipFile(
        fetch.archive("val")
    ) as images:
        for first in range(0, len(rows), PART):
            item = part(reader, coeff, rows, first, images, pin)
            allparts.append(item)
            print(
                "photos",
                first + item["photos"],
                sum(x["calls"] for x in allparts),
                round(c.cost(start)["wall_s"], 2),
                flush=True,
            )
    keys = {k: v for part_ in allparts for k, v in part_["files"].items()}
    s.verify(keys)
    calls = sum(x["calls"] for x in allparts)
    assert calls == len(rows) * len(s.FRAMES) + s.SUBSET * len(s.INTERVENTIONS)
    s.release(
        "emit",
        start,
        bound,
        fit=pin,
        source=trained["source"],
        ink=trained["ink"],
        gpu=meta,
        photos=len(rows),
        calls=calls,
        parts=allparts,
        contents=sum((s.W / k).stat().st_size for k in keys),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
