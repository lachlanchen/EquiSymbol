"""Render a camera calibration deck from type alone. All raw arrays stay local."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from radial.stream_atlas import luminance
from radial.stream_reading_pixels import panel
from research.prepare_stream_reading_layer import DEV, TYPE, FILES, LOCAL, PUBLIC, face, verified
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write

RECORD = PUBLIC / "paint.json"
FOLDER = LOCAL / "deck"
HERE = "research/paint_stream_reading_layer.py"
METHOD = "radial/stream_reading_pixels.py"
PIN = "f055644cdfb530f9c3dfcb332bdfdec8864a860eb7a29dc52ed34519e4b40bf3"


def source():
    return {
        p: sha(p)
        for p in [
            HERE,
            METHOD,
            "radial/stream_atlas.py",
            "radial/stream_typebank.py",
            "radial/stream_folio.py",
        ]
    }


def verify_plates(plates):
    if not __debug__ or sha(RECORD) != plates:
        raise ValueError("Incorrect plate signature")
    book = read(RECORD)
    assert book["source"] == source() and book["data"] == PIN
    verified(PIN)
    assert all(sha(FOLDER / p) == h for p, h in book["files"].items())
    return book


def draw(spec, letters, folder, groups):
    name = spec[0]
    f = face(spec)
    ids = []
    imgs = []
    for address, c in enumerate(letters):
        item = f.draw(c)
        if item is None:
            continue
        full, center = panel(luminance(item))
        if (not full.any()) != c.isspace():
            raise ValueError((name, address))
        ids.append(address)
        key = sha256(full.tobytes() + center.tobytes()).digest()
        groups[key].add(address)
        imgs.append([full, center])
    assert ids
    out = folder / (name + ".npz")
    np.savez(out, indices=np.asarray(ids, dtype="<i4"), pixels=np.asarray(imgs, dtype=np.uint8))
    return ids


def main(digest):
    unit = cpu()
    cv2.setNumThreads(1)
    t = perf_counter()
    if digest != PIN or RECORD.exists() or FOLDER.exists():
        raise ValueError("Verify source reservation")
    mat = verified(digest)
    letters = (FILES / "alphabet.txt").read_text()
    assert len(letters) == mat["classes"] == len(set(letters))
    sizes = []
    counts = np.zeros(len(letters), int)
    groups = defaultdict(set)
    devgroups = defaultdict(set)
    with TemporaryDirectory(dir=LOCAL) as tmp:
        out = Path(tmp)
        for art in TYPE:
            ids = draw(art, letters, out, groups)
            counts[ids] += 1
            sizes.append((art[0], len(ids)))
            print(*sizes[-1], round(perf_counter() - t, 3), flush=True)
        if not counts.min():
            raise ValueError(("No outline for label", np.flatnonzero(counts == 0)[:20]))
        dev_ids = draw(DEV, letters, out, devgroups)
        allowed = np.zeros(65536, bool)
        allowed[dev_ids] = True
        dev = np.fromfile(FILES / "dev.u16", dtype="<u2")
        mapping = set(sha for sha in devgroups if sha in groups)
        shared = set(i for g in mapping for i in devgroups[g] if i in groups[g])
        total = dict(
            data=digest,
            source=source(),
            drawings=dict(sizes),
            fit_images=int(counts.sum()),
            distinct=len(groups),
            multiple_labels=sum(len(x) > 1 for x in groups.values()),
            styles=dict(sorted(Counter(map(int, counts)).items())),
            dev=DEV[0],
            dev_images=len(dev_ids),
            dev_unique=len(devgroups),
            dev_multiple=sum(len(x) > 1 for x in devgroups.values()),
            dev_repeated=len(mapping),
            dev_label_overlap=len(shared),
            dev_cell_overlap=int(np.isin(dev, list(shared)).sum()),
            dev_readable=int(allowed[dev].sum()),
            dev_positions=len(dev),
            files={x.name: sha(x) for x in sorted(out.iterdir())},
        )
        out.rename(FOLDER)
    total["cost"] = receipt(unit, t)
    write(RECORD, total)
    print(sha(RECORD), {k: v for k, v in total.items() if k not in ("source", "files")}, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
