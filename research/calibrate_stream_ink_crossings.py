"""Only single-sign calibration examples set the rejection threshold.

The held images are then addressed without any scoring call.
"""

from __future__ import annotations
from collections import Counter, defaultdict
from io import BytesIO
from itertools import chain
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZipInfo
import sys

import numpy as np
from PIL import Image
from radial.stream_folio import png, Glyph, size_ok
from radial.stream_ink_crossings import crossings, ranked
from radial.stream_one_sign import project, original, measure
from research import grade_stream_sign_layout as last
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, write, read, ROOT, EVIDENCE
from research.emit_stream_inline import cpu, receipt

fired = last.fired
layout = fired.source
sign = layout.sign
RULE = "fcff8b550108f6a2a1c431ff61b217305e689ab48faa2f912094dd41f02b7b56"
PAGE = "1f6be7d21a645017d45bde42cb01f40645e0a11d1b41dad637da256f87ede6e0"
FIT = "7018f0288264cd2dbeb10a21d051029b2c569cdf3f6436af619ee7ebf8f36105"
LAST = "3885e749ad92af44df8c63bc1c2f31df09e58e622570c6a455a3e77e78e4cec4"
SCORES = "ecab2aa6aa749e66bdf00d2eb302d9788f3d4fc2876b1f571e5defaa6f5333ad"
PUB = layout.PUB / "crossings"
HERE = layout.HOME / "crossings"
PAGES = ROOT / "pages"
OUT = PUB / "calibration.json"
BOOKS = EVIDENCE / "pages.json"
CONTROLS = (
    "research/calibrate_stream_ink_crossings.py",
    "radial/stream_ink_crossings.py",
    "tests/test_stream_ink_crossings.py",
    "radial/stream_one_sign.py",
    "radial/glyph_input.py",
    "radial/stream_image_input.py",
    "radial/stream_folio.py",
    "research/reserve_stream_sign_layout.py",
    "research/emit_stream_sign_layout.py",
    "research/grade_stream_sign_layout.py",
)


def bind(pin):
    if not __debug__ or not pin or sha(PUB / "design.md") != pin or pin != RULE:
        raise ValueError("Use the registered camera check")
    assert sha(last.OUT) == LAST and sha(BOOKS) == PAGE and sha(fired.OUT) == SCORES
    assert sha(fired.training.OUT) == FIT and sha(PAGES / "dev.json") == read(BOOKS)["dev"]["index"]
    assert read(last.OUT)["fit"] == FIT and read(last.OUT)["predictions"] == SCORES
    return dict(
        design=pin,
        network=FIT,
        earlier=LAST,
        pages=PAGE,
        scores=SCORES,
        source=layout.FIRST,
        files={p: sha(p) for p in CONTROLS},
    )


def order(records):
    results = {}
    for source in sign.ORDER:
        values = [r["count"] for r in records if r["source"] == source]
        n = len(values)
        threshold = ranked(values)
        results[source] = dict(
            n=n,
            rank=min(n, (199 * (n + 1) + 199) // 200),
            limit=threshold,
            declined=sum(v > threshold for v in values),
        )
    assert sum(t["n"] for t in results.values()) == 14700
    limit = max(s["limit"] for s in results.values())
    return dict(limit=limit, groups=results, exceeds=sum(r["count"] > limit for r in records))


def calibrate(planes, links):
    subset = defaultdict(dict)
    for row in np.flatnonzero(links[:, 2]):
        k, i, _ = links[row]
        subset[sign.ORDER[k]][int(i)] = int(row)
    records = []
    for k, i, x in chain(sign.history("fit"), sign.typed()):
        row = subset[k].pop(i, None)
        if row is None:
            continue
        a, r = measure(x)
        assert r == 0 and np.array_equal(planes[row], a)
        assert int(sign.h(a)[:12], 16) % 20 == 0
        records.append(
            dict(source=k, ordinal=i, at=row, picture=sign.h(x.tobytes()), count=crossings(x))
        )
    assert not any(subset.values()) and len(records) == 14700
    return records


def historical(excluded):
    prior = set(excluded)
    found = Counter()
    seen = defaultdict(list)
    rejected = Counter()
    for k, i, gray in sign.history("dev"):
        found[k] += 1
        if found[k] <= 512 or len(seen[k]) >= 256:
            continue
        token = sign.h(measure(gray)[0])
        if token in prior:
            rejected[k] += 1
            continue
        prior.add(token)
        seen[k].append((i, Image.fromarray(gray).convert("RGBA")))
    assert set(seen) == set(sign.HISTORY) and all(len(r) == 256 for r in seen.values())
    for k in sign.HISTORY:
        q = seen[k]
        for j in range(128):
            left, a = q[2 * j]
            right, b = q[2 * j + 1]
            for view, im in layout.views(a, b):
                yield (
                    dict(
                        kind="independent",
                        group=k,
                        index=j,
                        addresses=[left, right],
                        view=view,
                        single=view in ("first", "second", "changed0", "changed1"),
                    ),
                    png(im),
                )


def prints():
    index = read(PAGES / "dev.json")["original"]
    assert len(index) == 156
    assert Counter(r["book"] for r in index) == read(BOOKS)["dev"]["pages"]
    for i, r in enumerate(index):
        b = (PAGES / "images" / (r["png"] + ".png")).read_bytes()
        assert sign.h(b) == r["png"]
        info = dict(kind="facsimile", group=r["book"], index=i, page=r["page"], single=False)
        yield dict(info, view="original"), b
        with Image.open(BytesIO(b)) as im:
            assert list(im.size) == r["size"] and max(im.size) > 720
            size = tuple(max(1, round(d * 720 / max(im.size))) for d in im.size)
            buf = BytesIO()
            im.convert("L").resize(size, Image.Resampling.LANCZOS).save(buf, "JPEG", quality=55)
        yield dict(info, view="reduced"), buf.getvalue()


def reserve(folder, planes):
    fit = {sign.h(p) for p in planes}
    assert len(fit) == len(planes)
    old = {sign.h(project(original(b))[0]) for _, _, b in fired.inputs()}
    assert len(old) == 8230
    rows = []
    counts = defaultdict(Counter)
    seen = set()
    with ZipFile(folder / "inputs.zip", "x") as archive:
        for q, b in chain(historical(fit | old), prints()):
            im = original(b)
            plane, ratio = project(im)
            token = sign.h(plane)
            table = counts[q["kind"]]
            table["cases"] += 1
            table["old"] += token in old
            table["training_singles"] += token in fit
            table["duplicate"] += token in seen
            table["uniform"] += not bool(plane.any())
            table["invalid_size"] += not size_ok(im.width + 9, im.height + 9)
            seen.add(token)
            member = f"{len(rows):05}.raster"
            archive.writestr(ZipInfo(member), b)
            rows.append(
                dict(
                    **q,
                    file=member,
                    png=sign.h(b),
                    plane=token,
                    pixels=Glyph.from_image(im).digest,
                    size=list(im.size),
                )
            )
    assert len(rows) == 3384
    return rows, dict(counts), seen


def matches(raw, shape, tests):
    mem = np.memmap(layout.MATERIAL / raw, dtype="u1", mode="r")
    return len(tests.intersection(sign.h(a) for a in mem.reshape(shape)))


def restore(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Supply the calibration digest")
    cfg = read(OUT)
    assert cfg["bindings"] == bind(RULE)
    assert all(sha(HERE / f) == p for f, p in cfg["files"].items())
    rec = list(load_rows(HERE / "calibration.jsonl.gz", cfg["files"]["calibration.jsonl.gz"]))
    assert cfg["selection"] == order(rec)
    return cfg


def main(pin):
    t = perf_counter()
    cg = cpu()
    binding = bind(pin)
    assert not OUT.exists() and not HERE.exists()
    fitted = fired.training.verify(FIT)
    planes, links = sign.signs(layout.FIRST)
    with TemporaryDirectory(dir=HERE.parent) as tmp:
        from pathlib import Path

        folder = Path(tmp) / "selection"
        folder.mkdir()
        rows = calibrate(planes, links)
        decision = order(rows)
        save_rows(folder / "calibration.jsonl.gz", rows)
        print("calibration", decision, flush=True)
        additions, counts, keys = reserve(folder, planes)
        write(folder / "new.json", additions)
        overlap = {f: matches(f, (-1, 48, 48), keys) for f in ("pairs.u8", "pages.u8")}
        assert bind(pin) == binding
        files = {f.name: sha(f) for f in sorted(folder.iterdir())}
        cost = receipt(cg, t)
        assert cost["seconds"] < 5400 and cost["swap_bytes"] == 0
        folder.rename(HERE)
    write(
        OUT,
        dict(
            bindings=binding,
            selection=decision,
            additional=counts,
            contact_overlaps=overlap,
            files=files,
            weights=fitted["weights"],
            cost=cost,
        ),
    )
    print(sha(OUT), counts, overlap, cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
