"""Bind every selected page to the corresponding original PDF and replay visible answers."""

from collections import Counter
from math import prod
from io import BytesIO
import sys
from zipfile import ZipFile
from PIL import Image
from equisymbol.document_eye import pages
from equisymbol.visual_dialogue.reading_field import grid
from research.reading_glance import seal as visible
from . import write, study as u, encode
from .study import c

STAGE = "seal"
ROWS = "sealed.gz"


def repaint(item, image, originals):
    assert item["rgb"] == pages.identity(image) and item["size"] == list(image.size)
    white = Image.new("RGB", image.size, "white")
    for x, j in zip(item["cuts"], item["numbers"], strict=True):
        pic = originals(j)
        box = tuple(x["box"])
        assert x["rgb"] == pages.identity(pic) == pages.identity(image.crop(box))
        white.paste(pic, box)
    assert white.tobytes() == image.tobytes()


def replay(release):
    _, plan, jobs, vectors, rows, places = write.inputs(release["rank"])
    tot = Counter()
    verified = []
    for g, job in enumerate(jobs):
        with ZipFile(u.file(release, write.name(g))) as bank, write.visible(
            job, vectors
        ) as draw:
            batch = write.read(bank, release["bindings"], release["rank"], g)
            names = {"records.json"}
            seen = set()

            def original(j):
                path = f"source/{j}.png"
                names.add(path)
                seen.add(str(j))
                data = bank.read(path)
                assert c.digest(data) == batch["sources"][str(j)]
                with Image.open(BytesIO(data), formats=["PNG"]) as image:
                    assert image.mode == "RGB"
                    return image.copy()

            for q, card in zip(job["questions"], batch["cards"], strict=True):
                i = q["row"]
                assert card["row"] == i
                question = encode.earlier.picture(q["text"])
                assert pages.identity(question) == q["ink"]
                choices = write.selected(q, job, rows[i], places[i])
                assert set(choices) == set(card["media"])
                assert set(card["pixels"]) == {k["rgb"] for k in card["media"].values()}
                arms = {}
                used = set()
                photos = {}
                for k, idx in choices.items():
                    key = tuple(idx)
                    if key not in photos:
                        frame, made = write.assemble(draw, idx)
                        repaint(made, frame, original)
                        photos[key] = made
                        del frame
                    spec = photos[key]
                    assert spec == card["media"][k]
                    rgb = spec["rgb"]
                    record = card["pixels"][rgb]["record"]
                    assert record["question"] == q["ink"] and record["view"] == rgb
                    assert (
                        record["writer"] == "ink"
                        and record["budget"] == 2560
                        and record["limit"] == 96
                        and record["bands"] is None
                    )
                    dims = [
                        list(grid(tuple(spec["size"]), 2560)),
                        list(grid(question.size, 384)),
                    ]
                    assert (
                        record["grids"] == dims
                        and record["page_positions"] == prod(dims[0])
                        and record["question_positions"] == prod(dims[1])
                    )
                    arms[k] = dict(
                        numbers=idx,
                        rgb=rgb,
                        reply=record["answer"],
                        sheet_positions=prod(dims[0]),
                        question_positions=prod(dims[1]),
                    )
                    if rgb not in used:
                        expected = {name: f"{i}/{rgb}/{name}" for name in write.CORE}
                        assert names.isdisjoint(expected.values())
                        names.update(expected.values())
                        tot["steps"] += visible.replay(
                            record, {f: bank.read(x) for f, x in expected.items()}
                        )
                        used.add(rgb)
                        tot["actual"] += 1
                        tot["assets"] += len(expected)
                tot["logical"] += len(arms)
                verified.append(
                    dict(group=g, row=i, ink=q["ink"], count=job["count"], arms=arms)
                )
            assert seen == set(batch["sources"])
            assert names == set(bank.namelist()) and len(names) == len(bank.namelist())
            tot["sheet_images"] += len(seen)
    assert tot["actual"] == release["actual"] and tot["logical"] == release["logical"]
    assert len(verified) == plan["questions"]
    return verified, dict(tot)


def main(pin):
    t, bind = u.begin(STAGE, u.R / "seal.py", u.path("write"), *write.FILES)
    release = u.read("write", pin)
    verified, count = replay(release)
    files = {ROWS: c.rows(u.W / ROWS, verified)}
    assert u.rows(dict(files=files), ROWS) == verified
    u.publish(
        STAGE,
        t,
        bind,
        write=pin,
        rank=release["rank"],
        files=files,
        questions=len(verified),
        **count,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
