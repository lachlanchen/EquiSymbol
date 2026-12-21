"""All preceding station and street questions, without a new prompt selection."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys
import cv2
import torch
from PIL import Image
import numpy as np
from equisymbol import find_print as api
from equisymbol.visual_dialogue import reading
from research.answer_region import writer
from research.printed_address import product as first
from radial.ilm.tokens import Pieces
from . import study as s
from .study import prior, c

OUT = s.A / "examples"


def validate(out, record, photo):
    for k, h in record["files"].items():
        c.check(out / k, h)
    box = record["selection"]["box"]
    original = photo.crop(tuple(box)).convert("RGBA")
    packet = reading.opaque((out / "word.eqg").read_bytes())
    assert (
        len(packet.cells) == 1 and packet.cells[0].digest == record["selection"]["mark"]
    )
    np.testing.assert_array_equal(packet.cells[0].pixels(), np.asarray(original))
    with Image.open(out / "word.png") as x:
        np.testing.assert_array_equal(
            np.asarray(x.convert("RGBA")), np.asarray(original)
        )
    with Image.open(out / "stimulus.png") as x:
        assert x.size == (128, 32)


def direct(finder, page, target, path):
    t = perf_counter()
    view = finder.index(page)
    u = perf_counter()
    result = finder.search(target, view=view)
    delta = perf_counter() - u
    direct = path / "named"
    rec = result.save(direct)
    validate(direct, rec, view[0])
    return dict(
        page_s=u - t,
        lookup_s=delta,
        box=rec["selection"]["box"],
        mark=rec["selection"]["mark"],
        parameters=rec["selection"]["parameters"],
    )


def compare(meta, previous):
    checks = dict(
        answer=meta["answer"] == previous["reply"],
        question=meta["files"]["question.png"] == previous["query"],
        initial=meta["selection"]["initial"] == previous["box"],
        page=meta["selection"]["source"] == previous["source"],
    )
    return checks


def real(raw, plan, paths, prior_run, tmp):
    t = perf_counter()
    device = "cuda:0"
    finder = api.Finder.load(device)
    model = api.Reader(raw, finder)
    torch.cuda.synchronize()
    load = perf_counter() - t
    rows = {}
    examples = {}
    reads = []
    count = {}

    def save(path, files):
        for f in files:
            src = path / f
            dest = OUT / path.name / f
            if dest.exists():
                c.check(dest, c.sha(src))
            else:
                c.install(dest, lambda out: out.write(src.read_bytes()))
                dest.chmod(0o644)
            examples[str(dest)] = c.sha(dest)

    def examine(k, part, page, target=None, *, keep=False, **kwargs):
        start = perf_counter()
        sample = model.ask(part, page=page, **kwargs)
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        dst = tmp / k
        details = sample.save(dst)
        first.validate(dst, details)
        row = details["selection"]
        parity = compare(details, prior_run["items"][k])
        text = details["text"]
        count["parameters"] = sample.selection.reply.about["parameters"]
        node = dict(
            seconds=elapsed,
            box=row["box"],
            initial=row["initial"],
            alternatives=row["alternatives"],
            candidates=row["proposals"],
            query=details["files"]["question.png"],
            answer=details["answer"],
            source=row["source"],
            mark=row["mark"],
            changed=row["box"] != row["initial"],
            parity=parity,
        )
        if target is not None:
            node["correct"] = bool(
                details["stop"] in c.STOP
                and text
                and c.normalize(text) == c.normalize(target)
            )
            node["named"] = direct(finder, page, target, dst)
        if keep:
            save(
                dst,
                [
                    "word.png",
                    "word.eqg",
                    "stimulus.png",
                    "named/word.png",
                    "named/word.eqg",
                    "named/stimulus.png",
                ],
            )
        rows[k] = node
        reads.append(elapsed)

    for q in plan["examples"]:
        examine(
            q["key"], q["ask"], paths[q["image"]].read_bytes(), q["target"], keep=True
        )
    example = plan["examples"][0]
    img = paths[example["image"]].read_bytes()
    parent = first.EXAMPLES / example["key"]
    examine(
        "glyphs",
        reading.opaque((parent / "question/glyphs.eqg").read_bytes()),
        img,
        phrase=False,
    )
    examine("image", (parent / "question.png").read_bytes(), img, phrase=False)
    ids = raw.proc.tokenizer.encode(example["ask"], add_special_tokens=False)
    examine("tokens", Pieces.partner(ids), img)
    examine("typed", example["ask"], img, typed=True)
    examine(
        "again",
        "What word do you see?",
        reading.opaque((parent / "word.eqg").read_bytes()),
        example["target"],
    )
    # Re-enter the actual new crop in a separate pass, even if it was the wrong word.
    new = tmp / example["key"] / "word.eqg"
    last = model.ask("What word do you see?", page=reading.opaque(new.read_bytes()))
    out = last.save(tmp / "repeat")
    first.validate(tmp / "repeat", out)
    assert out["selection"]["source"] == api.ink.visual_hash(
        api.photo(reading.opaque(new.read_bytes()))
    )
    count.update(
        crop_reentered=out["answer"],
        reads=len(rows),
        new_load_s=load,
        seconds=sum(reads),
        search_parameters=finder.components,
        matched={
            j: sum(v["parity"][j] for v in rows.values())
            for j in rows["again"]["parity"]
        },
        same_area=sum(not v["changed"] for v in rows.values()),
    )
    return rows, count, examples


def main(pin, demo):
    t = s.begin("product", True)
    prev, b = s.read("recount", pin)
    if not prev["verified"]:
        raise ValueError("Recount required")
    old = prior.read("product", demo)
    c.verify(old["files"])
    plan, paths = first.acquire(old["examples"])
    b.update(
        s.bind(
            s.R / "product.py",
            "equisymbol/find_print.py",
            "equisymbol/glyph_search_release.py",
            "equisymbol/reading.py",
            prior.R / "product.py",
            prior.path("product"),
        )
    )
    b.update(old["bindings"])
    b.update(old["files"])
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    details = {}
    with TemporaryDirectory(dir=s.W) as tmp, writer.opened(
        details, prior.INK
    ) as reader:
        rows, stats, files = real(reader, plan, paths, old, Path(tmp))
    c.verify(files)
    assert len(rows) == 29
    s.publish(
        "product",
        t,
        b,
        recount=pin,
        previous=demo,
        items=rows,
        model=stats,
        gpu=details,
        station_letters={
            k: sum(v["correct"] for key, v in rows.items() if key.startswith(k + "-"))
            for k in ("en", "zh")
        },
        files=files,
    )
    print(json.dumps(stats, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
