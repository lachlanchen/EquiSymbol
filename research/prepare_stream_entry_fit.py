"""Only reserved fit pages and fit words enter the paired visual lessons."""

import sys
import time
from pathlib import Path
import tempfile
import fitz
import numpy as np
from radial.stream_entry_pixels import normalize, band, typeset, compose, BOLD, OTHER
from radial.stream_entry_vision import NLETTERS
from research.stream_legend import sha, read, write
from research.stream_entry_inventory import PUBLIC, source, BOOKS, original
from research.reserve_stream_entries import SUBSET, RESERVE, cache
from research.emit_stream_inline import cpu, receipt

TEACH = PUBLIC / "teaching.json"
PLAN = PUBLIC / "learning.md"
KIT = SUBSET / "teaching"
AUDIT = PUBLIC / "addresses.json"
ROOM = BOLD.parent
FACES = (
    BOLD,
    ROOM / "LiberationSans-Regular.ttf",
    ROOM / "LiberationSerif-Bold.ttf",
    ROOM / "LiberationMono-Bold.ttf",
    ROOM.parent / "lato/Lato-Heavy.ttf",
    ROOM.parent / "dejavu/DejaVuSans-Bold.ttf",
    ROOM / "LiberationSerif-Regular.ttf",
)
COPIES = 8
SEED = 47005


def material(pin, second, third):
    if sha(RESERVE) != pin or sha(AUDIT) != second or sha(PLAN) != third:
        raise ValueError("Unverified training selection")
    result = read(RESERVE)
    assert result["eligible"] and read(AUDIT)["verified"] == pin
    inventory = PUBLIC / "inventory.json"
    assert sha(inventory) == result["inventory"]
    assert sha(SUBSET / "fit.json") == result["ledgers"]["fit"]
    assert OTHER not in FACES and len({sha(font) for font in FACES}) == len(FACES)
    assert all(sha(font) != sha(OTHER) for font in FACES)
    return result, read(inventory), read(SUBSET / "fit.json")


def lessons(im, t, rng):
    data = [normalize(band(im, t["left"]))]
    for j in range(COPIES - 1):
        offset = rng.uniform((-0.004, -0.003, -0.009, -0.002), (0.004, 0.003, 0.01, 0.0025))
        data.append(normalize(band(im, t["left"], *offset)))
    text = t["word"]
    prints = [normalize(typeset(text, face)) for face in FACES]
    for font in [FACES[0], FACES[2], FACES[4]]:
        prints.append(normalize(compose(typeset(text, font, separated=True))))
    labels = [ord(x) - 96 for x in text] + [0] * (NLETTERS - len(text))
    assert len(labels) == NLETTERS
    return np.stack(data), np.stack(prints), labels


def run(pin, audit, policy):
    tic = time.perf_counter()
    cg = cpu()
    inventory, orig, pages = material(pin, audit, policy)
    if not __debug__ or TEACH.exists() or KIT.exists():
        raise ValueError("Use one authenticated run")
    rng = np.random.default_rng(SEED)
    train = []
    max_rows = max(len(p["rows"]) for p in pages)
    boxes = np.full((len(pages), max_rows, 8), -1, np.float32)
    with tempfile.TemporaryDirectory(dir=SUBSET) as work:
        place = Path(work)
        images = np.lib.format.open_memmap(
            place / "pages.npy", "w+", dtype=np.uint8, shape=(len(pages), 1024, 640)
        )
        for b in BOOKS:
            assert orig["inputs"][b] == sha(source(b))
            with fitz.open(source(b)) as doc:
                for i, p in enumerate(pages):
                    if p["book"] != b:
                        continue
                    assert sha(cache(p)) == p["cache_sha256"]
                    images[i] = np.load(cache(p), allow_pickle=False)
                    im = original(doc[p["page"] - 1])
                    for j, r in enumerate(p["rows"]):
                        boxes[i, j] = r["left"] + r["right"]
                        train.append(lessons(im, r, rng))
                    if i % 100 == 0:
                        print("typesetting", i, len(train), flush=True)
        images.flush()
        del images
        np.save(place / "boxes.npy", boxes)
        for arr, name, dtype in zip(
            zip(*train, strict=True),
            ["heads", "queries", "labels"],
            [np.uint8, np.uint8, np.int64],
            strict=True,
        ):
            stack = np.stack(arr).astype(dtype)
            np.save(place / (name + ".npy"), stack, allow_pickle=False)
        files = {f.name: sha(f) for f in sorted(place.iterdir())}
        assert len(train) == sum(a["requests"] for a in inventory["counts"]["fit"].values())
        place.rename(KIT)
    write(
        TEACH,
        dict(
            reservation=pin,
            audit=audit,
            policy=policy,
            source=sha(Path(__file__)),
            pixels=sha(Path("radial/stream_entry_pixels.py")),
            model=sha(Path("radial/stream_entry_vision.py")),
            pages=len(pages),
            pairs=len(train),
            largest_group=max_rows,
            seed=SEED,
            scan_views=len(train) * COPIES,
            rendered=len(train) * len(train[0][1]),
            faces={f.name: sha(f) for f in FACES},
            held_face=sha(OTHER),
            files=files,
            cost=receipt(cg, tic),
        ),
    )
    print("done", len(pages), len(train), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
