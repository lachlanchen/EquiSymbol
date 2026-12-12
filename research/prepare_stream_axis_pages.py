"""Select private scans and dictionary controls by address before image classification."""

import sys
from pathlib import Path
from collections import Counter
import time
import fitz
from PIL import Image
import requests

from research.calibrate_stream_read_direction import (
    ROOT,
    TEMP,
    qualify,
    checked,
    cpu,
    receipt,
    write,
    sha,
    sources,
)
from research.stream_ancient_material import (
    IMAGES,
    inventory,
    INVENTORY,
    roster,
    fetch,
    key,
    read,
)
from research.check_stream_folio_gate import ROSTER, CONTROLS
from research.stream_plate_sources import draw, source, signature, NATIVE

INDEX = ROOT / "axis-sources.json"
SELECTION = ROOT / "axis-scans.json"
PAGES = TEMP / "axis-pages.json"
CODE = (
    Path(__file__),
    Path("research/stream_ancient_material.py"),
    Path("research/stream_plate_sources.py"),
)


def materials(pin):
    qualify(pin)
    base = roster(ROSTER)
    counts, groups, items = inventory()
    assert counts == base["counts"] and len(groups) == 132
    original = [row for part in ("dev", "test", "reserve") for row in base["cases"][part]]
    scans = []
    for ordinal, g in enumerate(groups):
        name = key("ancient/folio/v1/" + g)
        for side, entry in enumerate(
            sorted(items[g], key=lambda j: key("ancient/page/v1/" + j["image"]))[:2]
        ):
            if ordinal < 108:
                src = original[ordinal * 2 + side]
                if (name, entry["image"]) != (src["group"], src["image"]):
                    raise ValueError("different inventory")
            else:
                scans.append(
                    dict(
                        image=entry["image"],
                        index=entry["index"],
                        bytes=entry["size"],
                        path_sha=key(entry["path"]),
                        group=name,
                        side=side,
                        ordinal=len(scans),
                    )
                )
    assert len({s["image"] for s in original + scans}) == 264
    return scans


def select(pin):
    t = time.perf_counter()
    cg = cpu()
    if SELECTION.exists():
        raise FileExistsError(SELECTION)
    rows = materials(pin)
    write(SELECTION, dict(choice=pin, previous=ROSTER, cases=rows, resources=receipt(cg, t)))
    print(sha(SELECTION), len(rows), sum(r["bytes"] for r in rows))


def dictionary(pool):
    paths = sources()
    existing = [x for items in paths.values() for x in items]
    seen = set(x["raster"] for x in existing)
    counts = {}
    result = []
    for name in NATIVE:
        occupied = {x["page"] for x in existing if x["book"] == name}
        counts[name] = Counter(old=len(occupied))
        with fitz.open(source(name)) as book:
            raw = [n for n in range(1, len(book) + 1) if n not in occupied]
            run = raw[:24] + sorted(raw[24:], key=lambda j: key(f"axis/1/{name}/{j}"))
            for j, n in enumerate(run):
                page = draw(book, n)
                address = signature(page)
                if address in seen:
                    counts[name]["duplicate"] += 1
                    continue
                seen.add(address)
                if address in pool:
                    raise ValueError("cross-class duplicate")
                result.append(dict(book=name, page=n, raster=address, ordinal=len(result), early=j < 24))
                counts[name]["accepted"] += 1
                if counts[name]["accepted"] == 96:
                    break
        assert counts[name]["accepted"] >= 64
    return result, counts


def retrieve(pin):
    t = time.perf_counter()
    cg = cpu()
    if INDEX.exists():
        raise FileExistsError(INDEX)
    settings = checked(SELECTION, pin)
    rows = materials(settings["choice"])
    if rows != settings["cases"]:
        raise ValueError("different cohort")
    urls = {key(x["rfilename"]): x["rfilename"] for x in read(INVENTORY)["siblings"]}
    photos = set()
    with requests.Session() as session:
        for idx, row in enumerate(rows):
            fetch(row, session, urls)
            path = IMAGES / (row["image"] + ".png")
            if sha(path) != row["image"]:
                raise ValueError("wrong page")
            with Image.open(path) as image:
                if image.format != "PNG":
                    raise ValueError("wrong container")
                photos.add(signature(image.convert("L")))
            if (idx + 1) % 8 == 0:
                print(idx + 1, round(time.perf_counter() - t, 1))
    if len(photos) != 48:
        raise ValueError("repeated page")
    controls, summary = dictionary(photos)
    write(PAGES, controls)
    write(
        INDEX,
        dict(
            scans=pin,
            choice=settings["choice"],
            previous=CONTROLS,
            positive=len(photos),
            negative=len(controls),
            dictionary=summary,
            private=sha(PAGES),
            code={p.name: sha(p) for p in CODE},
            resources=receipt(cg, t),
        ),
    )
    print(sha(INDEX), summary, receipt(cg, t))


def new_images(pin):
    data = checked(INDEX, pin)
    if data["code"] != {p.name: sha(p) for p in CODE}:
        raise ValueError("source code changed")
    choice = checked(SELECTION, data["scans"])
    for row in choice["cases"]:
        path = IMAGES / (row["image"] + ".png")
        if sha(path) != row["image"]:
            raise ValueError("unexpected page")
        with Image.open(path) as img:
            yield (
                dict(
                    domain="ancient",
                    positive=True,
                    ordinal=row["ordinal"],
                    group=row["group"],
                    sha=row["image"],
                ),
                img.convert("RGB"),
            )
    controls = checked(PAGES, data["private"])
    for name in NATIVE:
        with fitz.open(source(name)) as pdf:
            for row in controls:
                if row["book"] != name:
                    continue
                page = draw(pdf, row["page"])
                if signature(page) != row["raster"]:
                    raise ValueError("altered dictionary scan")
                yield (
                    dict(
                        domain="dictionary",
                        positive=False,
                        group=name,
                        ordinal=row["ordinal"],
                        sha=row["raster"],
                        early=row["early"],
                    ),
                    page.convert("RGB"),
                )


if __name__ == "__main__":
    {"select": select, "retrieve": retrieve}[sys.argv[1]](sys.argv[2])
