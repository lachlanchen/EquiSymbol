"""Select and print additional documents without consulting any reader."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZipInfo
import sys
import numpy as np

from research import prepare_stream_flow as earlier
from research import stream_crop_material as materials
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows, save_rows

HERE = "research/prepare_stream_crop_transfer.py"
OLD = "research/prepare_stream_flow.py"
flow = materials.flow
STYLES = ("clean", "noisy")
STIMULI = materials.DEV / "images.json"
PIXELS = materials.DEV / "pages.zip"
STORE = materials.DEV / "reference.jsonl.gz"
PER_GROUP = 16
OPTIONS = ((0, 22), (1, 25), (2, 29), (0, 30), (1, 21), (2, 26))


def exclusion():
    names = ["prepared.jsonl.gz", "held.jsonl.gz", "images.json"]
    m = flow.verified(materials.PAPER, only=names)
    ids = set()
    tables = set()
    for f in names[:2]:
        for r in load_rows(flow.SOURCE / f, m["files"][f]):
            ids.add(r["identity"])
            tables.add(r["body"])
    assert len(ids) == len(tables) == 53537
    photos = {k for row in read(flow.SOURCE / names[2]) for k in row["images"].values()}
    return ids, tables, photos


def variant(gray, seed):
    rng = np.random.default_rng(seed)
    margins = rng.integers(0, 38, size=(2, 2))
    return earlier.editions(np.pad(gray, margins, constant_values=255))


def render(folder):
    ids, bodies, prior = exclusion()
    refs = []
    source = []
    counts = {}
    faces = [flow.Press(i, n) for i, n in OPTIONS]
    start = perf_counter()
    marks = Counter()
    with ZipFile(folder / PIXELS.name, "w") as z:
        for i, k in enumerate(flow.COLLECTIONS):
            collection = flow.Corpus(k, "dev")
            c = Counter()
            counts[k] = c
            for j in earlier.roster(flow.SEED + 100 * i + 1, collection.count):
                c["visited"] += 1
                u, t = collection.get(j, 480)
                parallel = earlier.body(t)
                if u in ids or parallel in bodies:
                    c["excluded"] += 1
                    continue
                if len(t) < 144:
                    c["short"] += 1
                    continue
                font = faces[(c["count"] + i) % len(faces)]
                seed = materials.seed(u)
                q = font.print(t, seed)
                if q is None:
                    c["unsupported"] += 1
                    continue
                gray, layout = q
                clean, noisy = variant(gray, seed)
                photos = {k: earlier.digest(v) for k, v in zip(STYLES, (clean, noisy), strict=True)}
                if len(set(photos.values())) < 2 or not prior.isdisjoint(photos.values()):
                    c["same_image"] += 1
                    continue
                for style, bytes_ in zip(STYLES, (clean, noisy), strict=True):
                    z.writestr(ZipInfo(photos[style]), bytes_)
                index = len(refs)
                info = dict(
                    id=index,
                    collection=k,
                    index=j,
                    identity=u,
                    body=parallel,
                    digest=flow.h(t),
                    font=font.index,
                    size=font.pt,
                    seed=seed,
                    layout=layout,
                    text=t,
                )
                refs.append(info)
                source.append(dict(id=index, images=photos))
                bodies.add(parallel)
                prior.update(photos.values())
                ids.add(u)
                c.update(count=1, positions=len(t), paragraphs=t.count("\n"))
                marks[f"{font.index}/{font.pt}"] += 1
                if c["count"] == PER_GROUP:
                    break
            print(
                i + 1,
                k,
                c["count"],
                "pages",
                len(source),
                "seconds",
                round(perf_counter() - start, 2),
                flush=True,
            )
    write(folder / STIMULI.name, source)
    save_rows(folder / STORE.name, refs)
    with ZipFile(folder / PIXELS.name) as z:
        assert len(z.namelist()) == 2 * len(source)
        assert all(earlier.digest(z.read(k)) == k for k in z.namelist())
    return dict(
        documents=len(source),
        images=len(source) * 2,
        positions=sum(len(r["text"]) for r in refs),
        source_groups=counts,
        fonts=marks,
        available=len(source) > 0,
    )


def stamp():
    return dict(
        schedule=materials.signature(),
        previous=sha(OLD),
        script=sha(HERE),
        degradation=sha("research/prepare_stream_paper_questions.py"),
    )


def verify(pin):
    if not pin or sha(materials.TEST) != pin:
        raise ValueError("Prior sources required")
    r = read(materials.TEST)
    assert r["bindings"] == stamp() and r["available"]
    assert r["files"] == {p.name: sha(p) for p in materials.DEV.iterdir()}
    rows = read(STIMULI)
    assert len(rows) == r["documents"] and set(rows[0]) == {"id", "images"}
    return rows


def main(study):
    t = perf_counter()
    cg = cpu()
    assert study == materials.STUDY and not materials.DEV.exists() and not materials.TEST.exists()
    pin = stamp()
    materials.STORE.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=materials.STORE) as tmp:
        path = Path(tmp)
        measurements = render(path)
        verify_files = {p.name: sha(p) for p in path.iterdir()}
        assert set(verify_files) == {p.name for p in (STIMULI, PIXELS, STORE)}
        assert pin == stamp()
        path.rename(materials.DEV)
    cost = receipt(cg, t)
    write(materials.TEST, dict(bindings=pin, files=verify_files, cost=cost, **measurements))
    print(sha(materials.TEST), len(verify(sha(materials.TEST))), measurements["positions"], cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
