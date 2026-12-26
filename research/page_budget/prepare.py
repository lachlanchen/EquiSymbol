"""Render one paper offline. Only requests and stored mark packets reach generation."""

from pathlib import Path
import sys
from time import perf_counter

import fitz
import numpy as np

from equisymbol import language as api
from equisymbol.visual_dialogue import ink
from research.sightline.checkout import list_files
from . import study as s, pairs
from .study import c


def bind(base):
    source = c.read(s.BASE, base)
    c.verify(source["bindings"])
    prior = c.check(Path("ilm-marks-files.txt"), source["listing"])
    assert set(prior.read_text().splitlines()).union(
        "/" + str(p) for p in [s.API, s.M, s.L]
    ) == set(s.L.read_text().splitlines())
    parts = list_files(s.L.read_text())
    assert len(parts) == source["installed"] + 3
    for f in parts:
        assert f.is_file() and not f.is_symlink()
    return s.bind(
        s.R / "pairs.py",
        s.R / "prepare.py",
        s.BASE,
        "research/sightline/checkout.py",
        *parts,
    ), parts


def store(directory, source):
    source.save(directory)
    assert api.Source.open(directory) == source
    return s.fileset(source)


def prepare(item, index, doc, camera):
    page = doc[item[0] - 1]
    t = perf_counter()
    im = pairs.raster(page)
    coords = pairs.centers(page, item)
    edited = pairs.swap(im, coords)
    assert edited != im and pairs.swap(edited, coords) == im
    diff = (np.array(im) != np.array(edited)).any(-1)
    # Check that both swapped rectangles have an intact perimeter.
    for x, y, r, b in coords:
        assert not (diff[[y, b - 1], x:r].any() or diff[y:b, [x, r - 1]].any())
    assert int(diff.sum()) == 2 * int(
        diff[coords[0][1] : coords[0][3], coords[0][0] : coords[0][2]].sum()
    )
    record = dict(
        page=item[0],
        table=item[1],
        size=im.size,
        boxes=coords,
        modified=int(diff.sum()),
        seconds=perf_counter() - t,
        versions=[],
    )
    folder = s.INPUT / str(index)
    for v, picture in enumerate([im, edited]):
        d = {}
        t = perf_counter()
        source = api.see(picture, camera=camera)
        assert source.image == picture
        d["raw"] = dict(
            rgb=ink.visual_hash(picture),
            files=store(folder / str(v) / "raw", source),
            seconds=perf_counter() - t,
        )
        for layout in s.VIEWS[1:]:
            t = perf_counter()
            view, inverse, bound = source.fit(896, margins_only=layout == "edges")
            sec = perf_counter() - t
            target = api.see(view, camera=camera)
            assert target.image == view
            assert inverse.recover(target.image) == picture
            d[layout] = dict(
                rgb=ink.visual_hash(view),
                files=store(folder / str(v) / layout, target),
                scale=bound,
                project_s=sec,
                seconds=perf_counter() - t,
            )
        record["versions"].append(d)
    # Equal geometry plus the same sampling budget in the two interventions.
    for layout in s.VIEWS:
        a, b = [v[layout] for v in record["versions"]]
        assert a["rgb"] != b["rgb"]
        if layout != "raw":
            assert (
                a["scale"]["grid"] == b["scale"]["grid"]
                and a["scale"]["new_size"] == b["scale"]["new_size"]
            )
    questions = []
    for language in ("en", "zh"):
        for j in (0, 1):
            text = pairs.prompt(item, language, j)
            q = api.see(text)
            assert q.read().spelling() == text and ink.supported(text)
            questions.append(
                dict(
                    language=language,
                    index=j,
                    prompt=c.digest(text),
                    files=store(folder / f"{language}{j}", q),
                )
            )
    record["key_sha256"] = [c.digest(x) for x in item[-2:]]
    record["questions"] = questions
    return record


def main(base):
    start = s.begin("data")
    files, parts = bind(base)
    camera = api.glyph_page.public_detector()
    panel = []
    with pairs.article() as f:
        for i, item in enumerate(pairs.ROWS):
            row = prepare(item, i, f, camera)
            panel.append(row)
            print("paper", item[0], round(c.cost(start)["wall_s"], 3), flush=True)
    assert len(panel) == len(set(q["page"] for q in panel)) == 16
    h = c.save(s.PANEL, panel)
    s.publish(
        "data",
        start,
        files,
        paper=pairs.DIGEST,
        pymupdf=fitz.VersionBind,
        resolution=144,
        roster=panel,
        cases=h,
        questions=64,
        requests=128,
        observations=len(s.ARMS) * 128,
        installed=len(parts),
        project_bytes=sum(f.stat().st_size for f in parts),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
