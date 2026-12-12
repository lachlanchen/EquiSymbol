"""Assemble the first half of the reserved page pairs and four additional controls."""

import sys
import time
from pathlib import Path
from collections import Counter
from PIL import Image
from research.prepare_stream_axis_pages import (
    INDEX,
    PAGES,
    signature,
    sources,
    sha,
    key,
    read,
    write,
    fetch,
    fitz,
    draw,
    source,
    NATIVE,
    ROSTER,
    roster,
    checked,
    cpu,
    receipt,
    IMAGES,
    INVENTORY,
    requests,
)
from research.calibrate_stream_book_script import LAST, TEMP, ROOT, checked_choice

CONTROL = "fe97f296dbc44fab6c826e8b6e11da21fafcfb255b15d405ba0a628e337925b9"
LEDGER = TEMP / "han-pages.json"
SHEET = ROOT / "han-pages.json"
SET = (*NATIVE, "origins")


def material(name):
    if name == "origins":
        p = Path.home() / "Downloads" / "Origins.pdf"
        if sha(p) != CONTROL:
            raise ValueError("Horizontal control changed")
        return p
    return source(name)


def subjects():
    b = roster(ROSTER)
    rows = b["cases"]["reserve"][:48]
    assert len({r["image"] for r in rows}) == 48 and len({r["group"] for r in rows}) == 24
    return rows


def prepare(pin):
    t = time.perf_counter()
    cg = cpu()
    checked_choice(pin)
    if SHEET.exists():
        raise FileExistsError(SHEET)
    prev = checked(INDEX, checked(ROOT / "axis-result.json", LAST)["index"])
    controls = checked(PAGES, prev["private"])
    older = [x for batch in sources().values() for x in batch] + controls
    memory = {x["raster"] for x in older}
    scans = subjects()
    urls = {key(x["rfilename"]): x["rfilename"] for x in read(INVENTORY)["siblings"]}
    with requests.Session() as session:
        for j, row in enumerate(scans):
            fetch(row, session, urls)
            path = IMAGES / (row["image"] + ".png")
            if sha(path) != row["image"]:
                raise ValueError("wrong page")
            with Image.open(path) as image:
                assert image.format == "PNG"
                stamp = signature(image.convert("L"))
                if stamp in memory:
                    raise ValueError("raster overlap")
                memory.add(stamp)
            if (j + 1) % 8 == 0:
                print(j + 1, round(time.perf_counter() - t, 1))
    groups = {}
    selected = []
    for name in SET:
        avoid = {r["page"] for r in older if r["book"] == name}
        used = Counter(prior=len(avoid))
        with fitz.open(material(name)) as pdf:
            pool = [n for n in range(1, len(pdf) + 1) if n not in avoid]
            order = pool[:16] + sorted(pool[16:], key=lambda n: key(f"han-layout/1/{name}/{n}"))
            for j, idx in enumerate(order):
                image = draw(pdf, idx)
                fingerprint = signature(image)
                if fingerprint in memory:
                    used["duplicates"] += 1
                    continue
                memory.add(fingerprint)
                selected.append(
                    dict(book=name, page=idx, ordinal=len(selected), raster=fingerprint, early=j < 16)
                )
                used["kept"] += 1
                if used["kept"] == 96:
                    break
        if used["kept"] < 64:
            raise ValueError("Insufficient independent pages")
        groups[name] = used
    write(LEDGER, selected)
    write(
        SHEET,
        dict(
            choice=pin,
            previous=LAST,
            original=ROSTER,
            control=CONTROL,
            code=sha(__file__),
            positive=[{k: v for k, v in x.items() if k in ("ordinal", "image", "group")} for x in scans],
            controls=groups,
            ledger=sha(LEDGER),
            resources=receipt(cg, t),
        ),
    )
    print(sha(SHEET), groups, receipt(cg, t))


def verified(pin):
    result = checked(SHEET, pin)
    if sha(__file__) != result["code"] or result["control"] != CONTROL or result["original"] != ROSTER:
        raise ValueError("changed inputs")
    checked_choice(result["choice"])
    return result


def gallery(pin):
    result = verified(pin)
    for r in result["positive"]:
        path = IMAGES / (r["image"] + ".png")
        if sha(path) != r["image"]:
            raise ValueError("wrong photograph")
        with Image.open(path) as im:
            yield (
                dict(
                    sha=r["image"],
                    ordinal=r["ordinal"],
                    positive=True,
                    domain="ancient",
                    group=r["group"],
                ),
                im.convert("RGB"),
            )
    data = checked(LEDGER, result["ledger"])
    for name in SET:
        with fitz.open(material(name)) as pdf:
            for row in data:
                if row["book"] == name:
                    image = draw(pdf, row["page"])
                    if signature(image) != row["raster"]:
                        raise ValueError("changed page")
                    yield (
                        dict(
                            sha=row["raster"],
                            ordinal=row["ordinal"],
                            positive=False,
                            domain="dictionary",
                            group=name,
                        ),
                        image.convert("RGB"),
                    )


if __name__ == "__main__":
    prepare(sys.argv[1])
