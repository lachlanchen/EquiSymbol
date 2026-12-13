"""Freeze physical camera inputs and a no-label donor permutation for all transfer cases."""

from __future__ import annotations

from collections import Counter
from hashlib import blake2b, sha256
import time
import os
import numpy as np
from radial.glyph_sign import outline, center
from radial.stream_brush import tile
from research import stream_stust as st
from research.prepare_stream_calligraphy import image_rows, PREP, FOLDER
from research.stream_legend import read, write, sha
from research.stream_exam_kit import save_rows, load_rows
from research.stream_heritage import TEMP, TARGET, unpack
from research.stream_brush_data import HIST
from research.stream_writing_draws import PLAN, SMALL
from research.stream_writing_faces import PUB, LOCAL
from research.emit_stream_inline import cpu, receipt

PRE = PUB / "test-images.json"
FILE = LOCAL / "test-images.u8"
META = LOCAL / "test-pixels.jsonl.gz"
STUST = "3141ee498ab690eb3443daac4d39b2ae24cb3bf0652acce86bce0973b6e50c15"
REPLAY = "5d7e5440169119950930adcea8e0333acfce316c8e181f4a54652bb370c0437c"
HCSU = "0db1c02a24f4825ea0419b2c78cd7d25ba390d5b131fd870f67213a27e20d27e"
SECOND = "6e7bb224fc835961cc8e318dd30264ff288767b8fdf9620e73f497a1626f869f"
SETS = ("stust", "bei", "tie", "history")


def sources():
    if not __debug__:
        raise ValueError("integrity checks disabled")
    files = {
        TEMP: HIST,
        st.STORE: STUST,
        st.PUB / "verify.json": REPLAY,
        PREP: HCSU,
        FOLDER / "verification.json": SECOND,
        PUB / "plan.md": PLAN,
        PUB / "dictionary.md": SMALL,
    }
    for k, v in files.items():
        assert sha(k) == v
    assert read(st.PUB / "verify.json")["inventory"] == STUST
    digests = read(TEMP)["files"]
    for k in ("test.u8", "test.bits", "test.code"):
        assert sha(TARGET / k) == digests[k]
    return dict(
        sources={str(k): v for k, v in files.items()},
        programs={
            p: sha(p)
            for p in [
                "research/prepare_stream_writing_test.py",
                "radial/stream_brush.py",
                "radial/glyph_sign.py",
                "radial/glyph_pixels.py",
                "research/stream_stust.py",
                "research/stream_heritage.py",
                "research/prepare_stream_calligraphy.py",
            ]
        },
    )


def check_label_free(pin):
    assert __debug__ and sha(PRE) == pin
    h = read(PRE)
    assert h["pins"] == sources() and h["tiles"] == sha(FILE)
    meta = list(load_rows(META, h["pixels"]))
    data = np.memmap(FILE, "u1", "r").reshape(-1, 48, 48)
    assert len(meta) == len(data) == 55531 + 7020 + 13701
    assert tuple(dict.fromkeys(w["corpus"] for w in meta)) == SETS
    for i, (r, x) in enumerate(zip(meta, data, strict=True)):
        assert not ({"c", "label", "writer", "hand", "known", "clean"} & r.keys())
        assert r["i"] == i and sha256(x.tobytes()).hexdigest() == r["normalized"]
        other = meta[r["exchange"]]
        assert other["shape"] != r["shape"] and other["corpus"] == r["corpus"]
    return meta, data


def recordings():
    # The parquet column projection requests only the original image.
    key = read(st.STORE)["source"]
    for i, (raw, y) in enumerate(zip(st.images(st.source()), load_rows(st.VIEW, key), strict=True)):
        image, x, flags = st.inspect(raw)
        assert dict(i=i, **flags) == y
        yield "stust", i, flags["raw"], image, x
    # Obtain the physical member exclusively from the earlier archive address.
    for row, image in image_rows(HCSU):
        x = tile(image)
        assert row["shape"] == (outline(x).hex() if x is not None else None)
        yield row["corpus"], row["order"], row["sha"], image, x
    # The historical archive is bit-packed, one for ink. Its width is captured
    # by each original bit range. The semantic roster is not needed here.
    from PIL import Image
    import orjson

    f = read(TEMP)["files"]
    assert sha(TARGET / "test.jsonl") == f["test.jsonl"]
    old = np.memmap(TARGET / "test.u8", "u1", "r").reshape(-1, 48, 48)
    with (TARGET / "test.jsonl").open("rb") as meta, (TARGET / "test.bits").open("rb") as stream, (
        TARGET / "test.code"
    ).open("rb") as codes:
        for i, (raw, expected) in enumerate(zip(meta, old, strict=True)):
            address = orjson.loads(raw)
            assert stream.tell() == address["offset"]
            packed = stream.read(address["size"])
            assert sha256(packed).hexdigest() == address["sha"]
            ink = unpack(packed)
            x = center(ink)[0]
            assert np.array_equal(expected, x) and outline(x) == codes.read(128)
            yield "history", i, address["sha"], Image.fromarray((1 - ink) * 255), x
        assert stream.read(1) == codes.read(1) == b""


def exchange(rows):
    for key in SETS:
        ids = [r["i"] for r in rows if r["corpus"] == key]
        if len({rows[i]["shape"] for i in ids}) < 2:
            raise ValueError("need different inputs")
        for j, i in enumerate(ids):
            donor = (j + 1) % len(ids)
            while rows[i]["shape"] == rows[ids[donor]]["shape"]:
                donor = (donor + 1) % len(ids)
            rows[i]["exchange"] = ids[donor]


def run():
    t = time.perf_counter()
    root = cpu()
    pins = sources()
    assert not any(f.exists() for f in (PRE, FILE, META))
    rows = []
    tmp = FILE.with_suffix(".tmp")
    with tmp.open("wb") as data:
        for i, (group, source, key, image, x) in enumerate(recordings()):
            view = x.tobytes() if x is not None else bytes(48 * 48)
            data.write(view)
            rows.append(
                dict(
                    i=i,
                    corpus=group,
                    index=source,
                    source=key,
                    size=image.size,
                    rgba=sha256(image.convert("RGBA").tobytes()).hexdigest(),
                    normalized=sha256(view).hexdigest(),
                    shape=blake2b(outline(x), digest_size=16).hexdigest() if x is not None else None,
                )
            )
            if not (i + 1) % 10000:
                print(group, i + 1, round(time.perf_counter() - t, 2), flush=True)
    exchange(rows)
    assert len(rows) == 76252
    counts = Counter(x["corpus"] for x in rows)
    assert counts["history"] == 13701 and counts["stust"] == 55531
    os.replace(tmp, FILE)
    assert pins == sources()
    write(
        PRE,
        dict(
            pins=pins,
            tiles=sha(FILE),
            pixels=save_rows(META, rows),
            sizes=counts,
            empty=Counter(x["corpus"] for x in rows if x["shape"] is None),
            cost=receipt(root, t),
        ),
    )
    check_label_free(sha(PRE))
    print("verified", sha(PRE), counts)


if __name__ == "__main__":
    run()
