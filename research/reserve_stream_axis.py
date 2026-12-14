"""Recover every old byte and fix *only* the two classes of reversed axis labels."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import gc
import sys
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image

from radial.stream_folio import png, Glyph
from radial.stream_one_sign import measure, project, original
from research import prepare_stream_run_camera as old
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_inline import cpu, receipt

roster = old.enrol
cam = old.vision
sign = old.sign
PUBLIC = roster.PUB / "orientation"
PRIVATE = roster.DIR / "orientation"
SOURCE = PUBLIC / "inputs.json"
DATA = PRIVATE / "inputs"
POLICY = "3f3c5e690f058d329bd93407bf6d8da048fa8e15c593e56adac5a52b2b6c869a"
ARRAYS = "d1b328160c9b9262f8d552259a4f0fd9a11365bc06aaadee3e67e74724edbf3b"
CLAIM = "ff7e9f223cf99eeb62c801746a4013d75ab94e107297233882db2b1b3096bb2d"
EVIDENCE = "cc8f4bd426126f916fd05ce81591429e9654cf4dbfa2c7ccc8a168fefdc01b46"
PREVIOUS = "df337e55c201a2e06edad0d6399b62357e2c24082deeb180e0fed36ee5afd68e"
CODE = ("research/reserve_stream_axis.py", "tests/test_reserve_stream_axis.py")


def binding(pin):
    if not __debug__ or pin != POLICY or sha(PUBLIC / "protocol.md") != pin:
        raise ValueError("Expected the original registered correction")
    for name, key in (
        ("fit", PREVIOUS),
        ("freeze", EVIDENCE),
        ("result", CLAIM),
        ("examples", ARRAYS),
        ("source", old.SOURCES),
    ):
        if sha(roster.PUB / (name + ".json")) != key:
            raise ValueError("Changed original study")
    return dict(
        plan=pin,
        roster=old.SOURCES,
        train=ARRAYS,
        first=PREVIOUS,
        raw=EVIDENCE,
        result=CLAIM,
        code={f: sha(f) for f in CODE},
    )


def relabel(style, target):
    if style not in ("equal", "square"):
        return target
    n, v = cam.decode(target)
    return cam.label(n, not v)


def witness():
    """Read direction by *which end is black*, without the numeric label decoder."""
    a, b = np.zeros((5, 3), dtype="u1"), np.full((2, 4), 255, dtype="u1")
    records = []
    for style in ("equal", "square"):
        for orientation in (False, True):
            plane, pos = old.assemble([a, b], orientation, None, style)
            rows = plane[: len(plane) // 4].mean() < 16 and plane[-len(plane) // 4 :].mean() > 239
            columns = (
                plane[:, : plane.shape[1] // 4].mean() < 16
                and plane[:, -plane.shape[1] // 4 :].mean() > 239
            )
            original = cam.label(2, orientation)
            corrected = relabel(style, original)
            assert float(pos[0]) == 0.5 and bool(rows) != bool(columns)
            assert bool(rows) != orientation and corrected == (8 if rows else 1)
            records.append(
                dict(
                    style=style,
                    intended_vertical=orientation,
                    vertical=bool(rows),
                    before=original,
                    after=corrected,
                )
            )
    return records


def check_examples(groups, folder, name, metadata):
    cal = int(name == "cal")
    n = old.SETS[name]
    rng = np.random.Generator(np.random.PCG64(old.SEED + 150 + cal))
    view = np.memmap(old.DIR / (name + ".u8"), mode="r", dtype="u1", shape=(n, 2, cam.H, cam.W))
    with np.load(old.DIR / (name + ".npz"), allow_pickle=False) as arrays:
        labels = arrays["labels"]
        ratios = arrays["ratios"]
        target = arrays["targets"]
    rows = Counter()
    corrected = np.empty_like(labels)
    for i in range(n):
        kind, images, ratio, label, positions = old.example(groups, i, cal, rng)
        rows[kind] += 1
        a = np.zeros(cam.ORDER, dtype="<f4")
        a[: len(positions)] = positions
        if not (
            labels[i] == label
            and np.float32(ratio).tobytes() == ratios[i].tobytes()
            and view[i].tobytes() == images.tobytes()
            and target[i].tobytes() == a.tobytes()
        ):
            raise ArithmeticError(f"Physical mismatch in {name} at {i}")
        corrected[i] = relabel(kind, label)
        if i % 32768 == 0:
            print(name, i, flush=True)
    changed = labels != corrected
    assert rows == metadata["counts"] and changed.sum() == rows["equal"] + rows["square"]
    assert (np.abs(labels[changed] - corrected[changed]) == cam.ORDER).all()
    assert np.array_equal(labels > 0, corrected > 0)
    corrected.astype("u1").tofile(folder / (name + ".labels"))
    by_type = np.bincount(corrected, minlength=15)
    assert by_type[0] == metadata["classes"][0]
    return dict(
        rows=n,
        identical_views=n * 2,
        identical_image_bytes=view.nbytes,
        identical_targets=n,
        corrected=int(changed.sum()),
        moved_vertical=int((corrected > labels).sum()),
        moved_horizontal=int((corrected < labels).sum()),
        classes=by_type.tolist(),
        composition=rows,
    )


def further(prior):
    base = roster.base
    base.restore(roster.CALIBRATION)
    planes, _ = sign.signs(old.layout.FIRST)
    blocked = {sign.h(plane) for plane in planes}
    blocked.update(sign.h(project(original(b))[0]) for _, _, b in base.fired.inputs())
    blocked.update(r["plane"] for r in read(base.HERE / "new.json"))
    log = {"exclude": len(blocked)}
    before = roster.members(blocked, log)
    assert log == prior["sources"]
    first = {k: {j for j, _ in v} for k, v in before.items()}
    old_ids = defaultdict(set)
    for row in load_rows(roster.DATA / "bounds.jsonl.gz", prior["files"]["bounds.jsonl.gz"]):
        if row["kind"] in {"one", "long"}:
            old_ids[row["source"]].update(row["members"])
    assert old_ids == first and all(len(q) == 768 for q in first.values())
    enrolled = defaultdict(list)
    seen = Counter()
    rejects = Counter()
    for k, j, gray in sign.history("dev"):
        seen[k] += 1
        if seen[k] <= 1024 or j in first[k] or len(enrolled[k]) >= 768:
            continue
        plane = measure(gray)[0]
        key = sign.h(plane)
        if key in blocked or not plane.any() or gray.min() == gray.max():
            rejects[k] += 1
            continue
        blocked.add(key)
        enrolled[k].append((j, Image.fromarray(gray).convert("RGBA")))
    counts = {k: len(enrolled[k]) for k in sign.HISTORY}
    assert all(not (set(j for j, _ in enrolled[k]) & first[k]) for k in counts)
    return enrolled, dict(
        prior=log, selected=counts, rejected=rejects, shortfall={k: 768 - n for k, n in counts.items()}
    )


def independent(folder, baseline):
    chosen, inv = further(baseline)
    size = 0
    for examples in chosen.values():
        pairs = min(len(examples) // 2, 128)
        size += pairs * 6
        if len(examples) >= 259:
            size += 2 * len(tuple(roster.lengths(len(examples) - 256)))
    records = []
    answers = []
    with ZipFile(folder / "images.zip", "x") as archive:
        for i, (row, image, boxes) in enumerate(islice(roster.panels(chosen), size)):
            assert row["kind"] in ("one", "pair", "squeezed", "long")
            key = f"{i:05}.png"
            raw = png(image)
            assert original(raw).tobytes() == image.tobytes()
            archive.writestr(ZipInfo(key), raw)
            records.append(
                dict(
                    id=i,
                    entry=key,
                    source=sign.h(raw),
                    size=image.size,
                    rgba=Glyph.from_image(image).digest,
                )
            )
            answers.append(dict(id=i, **row, boxes=boxes))
    assert len(records) == size
    previous = {
        b["source"] for b in load_rows(roster.DATA / "rows.jsonl.gz", baseline["files"]["rows.jsonl.gz"])
    }
    if any(q["source"] in previous for q in records):
        raise ValueError("Original repeated")
    save_rows(folder / "rows.jsonl.gz", records)
    save_rows(folder / "bounds.jsonl.gz", answers)
    counts = Counter(q["kind"] for q in answers)
    return dict(
        sources=inv,
        cases=size,
        counts=counts,
        categories=Counter(q["kind"] + "/" + q["source"] for q in answers),
        qualified=min(inv["selected"].values()) >= 128
        and counts["pair"] >= 256
        and counts["long"] >= 100,
    )


def main(pin):
    start = perf_counter()
    root = cpu()
    expected = binding(pin)
    if DATA.exists() or SOURCE.exists():
        raise FileExistsError("Preserve every seal")
    prior = roster.restore(old.SOURCES)
    material = old.verified(ARRAYS)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=PRIVATE) as tmp:
        folder = Path(tmp) / "inputs"
        folder.mkdir()
        fresh = independent(folder, prior)
        print(fresh, flush=True)
        gc.collect()
        proof = witness()
        groups, records = old.load_sources()
        assert records == material["records"]
        stats = {k: check_examples(groups, folder, k, material["composition"][k]) for k in old.SETS}
        files = {f.name: sha(f) for f in sorted(folder.iterdir())}
        assert binding(pin) == expected
        folder.rename(DATA)
        cost = receipt(root, start)
        assert cost["swap_bytes"] == 0 and cost["seconds"] < 7200
        write(
            SOURCE,
            dict(bindings=expected, extra=fresh, tests=proof, matched=stats, files=files, cost=cost),
        )
        print(SOURCE, sha(SOURCE), cost, flush=True)


def verify(pin):
    if not __debug__ or not pin or sha(SOURCE) != pin:
        raise ValueError("Authenticate new input and class projection")
    r = read(SOURCE)
    assert r["bindings"] == binding(POLICY)
    for f, h in r["files"].items():
        if sha(DATA / f) != h:
            raise ValueError("Changed release " + f)
    return r


def inputs(pin):
    r = verify(pin)
    with ZipFile(DATA / "images.zip") as archive:
        assert len(archive.namelist()) == r["extra"]["cases"]
        for i, q in enumerate(load_rows(DATA / "rows.jsonl.gz", r["files"]["rows.jsonl.gz"])):
            image = archive.read(q["entry"])
            assert q["id"] == i and sign.h(image) == q["source"]
            yield q, image


if __name__ == "__main__":
    main(*sys.argv[1:])
