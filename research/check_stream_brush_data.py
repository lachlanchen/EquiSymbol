"""Check pixels, source identities and collisions independently from the sampling program."""

import hashlib
from io import BytesIO
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
import resource

import cv2
import numpy as np
from PIL import Image, ImageFont
from research.stream_brush_data import (
    DATA,
    PUBLIC,
    LOCAL,
    TARGET,
    NUMBER,
    BANK,
    STYLES,
    FACES,
    TRAIN,
    DEV,
    EXTRA,
    LETTERS,
    font,
    MANUSCRIPT,
    BOOK,
    MANIFEST,
    load_rows,
    read,
    write,
    sha,
    photos,
)
from research import stream_print_bank as archive
from radial.glyph_sign import center
from radial.glyph_pixels import ink_field


CHECK = PUBLIC / "verification.json"


def binary(tile):
    return np.packbits(
        (cv2.resize(tile, (32, 32), interpolation=cv2.INTER_AREA) >= 110).flatten()
    ).tobytes()


def check(pin, hold):
    t = time.perf_counter()
    cv2.setNumThreads(1)
    if not __debug__ or sha(DATA) != pin or CHECK.exists():
        raise ValueError("Expected enrollment")
    d = read(DATA)
    original = LOCAL / "preparation-machine.json"
    assert sha(original) == d["receipt"]["initial"]
    machine = read(original)
    assert machine["files"] == d["files"] and machine["groups"] == d["groups"]
    assert {Path(x).name: v for x, v in d["bindings"].items()} == {
        Path(x).name: v for x, v in machine["bindings"].items()
    }
    for p in [TRAIN, DEV, EXTRA, LETTERS]:
        assert sha(p) == d["files"][p.name]
    alphabet = read(LETTERS)
    assert alphabet == sorted(set(alphabet)) and len(alphabet) == d["classes"]
    x = np.memmap(TARGET / "fit.u8", mode="r", dtype="u1").reshape(-1, 48, 48)
    y = np.memmap(EXTRA, mode="r", dtype="u1").reshape(-1, 48, 48)
    assert len(x) == NUMBER
    a = np.memmap(BANK / "atlas.bin", mode="r", dtype="u1").reshape(-1, 48, 48)
    places = np.load(BANK / "index.npy")[0, :10]
    cmap = {s: places[:, i] for i, s in enumerate(read(BANK / "alphabet.json")["alphabet"])}
    report = archive.check(MANUSCRIPT, archive.OPT, archive.BANK, archive.LABELS)
    # Read addressed originals over the same training bank, never the query files.
    with np.load(archive.BANK, allow_pickle=False) as f:
        which = np.flatnonzero(
            np.array([z["kind"] == "manuscript" for z in report["reference_faces"]])[f["faces"]]
        )
        ix = f["addresses"][which]
        cc = archive.LABELS.read_text()
        manuscript = {
            (cc[j], hashlib.sha256(v).digest())
            for j, v in zip(ix, f["images"][which], strict=True)
            if j >= archive.NOVEL
        }
    with np.load(archive.OPT, allow_pickle=False) as f:
        man = f["images"]
    hand = {
        r["index"]: r
        for r in load_rows(BOOK, read(MANIFEST)["ledger"])
        if r["split"] == "Training" and r["decision"] == "eligible"
    }
    raw = {}
    groups = {}
    for j, b in zip(hand, photos(r["oid"] for r in hand.values()), strict=True):
        r = hand[j]
        assert hashlib.sha256(b).hexdigest() == r["sha"]
        with Image.open(BytesIO(b)) as im:
            raw[j] = center(ink_field(im))[0]
        groups.setdefault(r["label"], []).append(
            (hashlib.sha256(("ink-name/hold/" + r["sha"]).encode()).hexdigest(), j)
        )
    withheld = {min(k)[1] for k in groups.values() if len(k) >= 3}
    fonts = {
        k: ImageFont.truetype(str(font(k)), 64, layout_engine=ImageFont.Layout.BASIC) for k in FACES
    }
    checkdir = LOCAL / "inspection"
    checkdir.mkdir(exist_ok=False)
    files = {}
    db = sqlite3.connect(":memory:")
    db.execute(
        "create table tiles(part text,origin text,head text,shape blob primary key) without rowid"
    )
    h = (TARGET / "fit.jsonl").open("rb")
    n = 0
    for part, f in [("training", TRAIN), ("development", DEV)]:
        for r in load_rows(f, d["files"][f.name]):
            c, i, o, j = r["c"], r["i"], r["origin"], r["source"]
            assert c == alphabet[r["label"]] and r["label"] >= 0
            sample = x[i] if i < NUMBER else y[i - NUMBER]
            mark = binary(sample)
            assert hashlib.blake2b(mark, digest_size=16).hexdigest() == r["shape"]
            if o == "history":
                z = json.loads(next(h))
                assert (
                    i == n == j and z["c"] == c and z["shape"] == r["shape"] and z["stage"] == r["style"]
                )
            elif o == "hand":
                assert hand[j]["label"] == c and (j in withheld) == (part == "development")
                assert np.array_equal(raw[j], sample)
            elif o == "brush":
                name = "LongCang" if part == "development" else STYLES[r["style"]]
                assert chr(j) == c and (name == "LongCang") == (part == "development")
                mask = fonts[name].getmask(c, "L")
                u = np.array(mask, dtype=np.float32).reshape(mask.size[::-1]) / 255
                assert np.array_equal(center(u)[0], sample)
            elif o == "manuscript":
                assert (c, hashlib.sha256(man[j]).digest()) in manuscript
                assert np.array_equal(center(man[j].astype("f4") / 255)[0], sample)
            elif o == "print":
                assert j in cmap[c] and np.array_equal(center(a[j].astype("f4") / 255)[0], sample)
            else:
                raise ValueError(o)
            db.execute("insert into tiles values(?,?,?,?)", (part, o, c, mark))
            tag = part, o, r["style"]
            take = files.setdefault(tag, [])
            if len(take) < 2:
                fn = checkdir / f"{n:08}.png"
                Image.fromarray(255 - sample).save(fn)
                take.append(fn)
            n += 1
            if n % 50000 == 0:
                print(n, round(time.perf_counter() - t, 2), flush=True)
    assert next(h, None) is None
    h.close()
    out = db.execute(
        "select part,origin,count(*),count(distinct head) from tiles group by part,origin"
    ).fetchall()
    for part, o, n1, n2 in out:
        assert (n1, n2) == tuple(d["groups"][part][o][k] for k in ("n", "characters"))
    assert len(out) == sum(len(v) for v in d["groups"].values())
    assert db.execute("select count(distinct head) from tiles where part='training'").fetchone()[
        0
    ] == len(alphabet)
    # This is a post-inventory separation audit. No identity, reading or artist is used.
    path = PUBLIC.parent / "transfer/preparation.json"
    if sha(path) != hold:
        raise ValueError("External exposure file")
    db.execute("create table exam(shape blob primary key) without rowid")
    for r in load_rows(LOCAL.parent / "transfer/records.jsonl.gz", read(path)["ledger"]):
        db.execute("insert into exam values(?)", (bytes.fromhex(r["shape"]),))
    compared = db.execute("select count(*) from exam").fetchone()[0]
    overlap = dict(db.execute("select part,count(*) from exam join tiles using(shape) group by part"))
    montage = checkdir / "view.jpg"
    names = [p for values in files.values() for p in values]
    subprocess.run(
        ["montage", *map(str, names), "-tile", "8x", "-geometry", "60x60+3+3", str(montage)], check=True
    )
    write(
        CHECK,
        dict(
            inventory=pin,
            code=sha(__file__),
            counts=out,
            scanned=n,
            held=hold,
            compared=compared,
            overlap=overlap,
            visuals=len(names),
            proof=sha(montage),
            wall=time.perf_counter() - t,
            cpu=time.process_time(),
            max_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )
    print(sha(CHECK), n, compared, overlap, flush=True)


if __name__ == "__main__":
    check(*sys.argv[1:])
