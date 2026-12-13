"""Inventory an external writing system as pixels. Keep every source independent of the key."""

from collections import Counter
from hashlib import blake2b, sha256
from io import BytesIO
import time
import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from radial.glyph_sign import outline
from radial.stream_brush import tile
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import write, sha, read
from research.stream_brush_data import DATA, TRAIN, DEV, LETTERS
from research.stream_exam_kit import save_rows, load_rows
from research.stream_stust_release import PUB, HOME, ARCHIVE, REPORT, FILE, authenticate

BRUSH = "36a48eacc25d9b2bba42df864021d141d89a5779d78d47d4c5db513ea00f0036"
STORE = PUB / "inventory.json"
VIEW = HOME / "inputs.jsonl.gz"
TRUTH = HOME / "truth.jsonl.gz"
PANEL = HOME / "first.png"


def dg(b):
    return sha256(b).hexdigest()


def earlier():
    assert sha(DATA) == BRUSH
    metadata = read(DATA)["files"]

    def keys(path):
        return {r["shape"] for r in load_rows(path, metadata[path.name])}

    assert sha(LETTERS) == metadata[LETTERS.name]
    old = keys(TRAIN)
    known = keys(DEV)
    assert len(old) == 488508 and not old.intersection(known)
    return old, known, set(read(LETTERS))


ARCHIVE_PIN = "6cc4e474f4ad7161674c83ee0e49e0c6408ce66384a814fbd249f967a2be9d36"


def source():
    authenticate()
    if sha(REPORT) != ARCHIVE_PIN or sha(ARCHIVE) != FILE:
        raise ValueError("Unverified external data")
    p = pq.ParquetFile(ARCHIVE)
    assert p.schema_arrow.names == ["character", "writer_id", "image"] and p.metadata.num_rows == 55531
    return p


def images(p):
    for batch in p.iter_batches(256, columns=["image"], use_threads=False):
        yield from batch.column(0).to_pylist()


def identity(p):
    for batch in p.iter_batches(256, columns=["character", "writer_id"], use_threads=False):
        yield from zip(*(c.to_pylist() for c in batch.columns), strict=True)


def inspect(raw):
    if not raw or len(raw) > 1 << 20:
        raise ValueError("size")
    with Image.open(BytesIO(raw)) as f:
        if f.format != "PNG" or f.mode != "L" or f.width * f.height > 1024**2:
            raise ValueError("image")
        f.load()
        g = f.copy()
    x = np.asarray(g)
    a = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if not np.array_equal(x, a):
        raise AssertionError("Two decodes differ")
    view = tile(g)
    flags = dict(
        width=g.width,
        height=g.height,
        byte_count=len(raw),
        raw=dg(raw),
        gray=dg(x.tobytes()),
        polarity="dark" if np.median(x) > (int(x.min()) + int(x.max())) / 2 else "light",
        prepared=dg(view.tobytes()) if view is not None else None,
        shape=blake2b(outline(view), digest_size=16).hexdigest() if view is not None else None,
    )
    return g, view, flags


def reason(v, key, conflicts, prior, used):
    if "decode_error" in v:
        return "error"
    if not key or len(key) != 1 or key.isspace():
        return "no_label"
    u = v["shape"]
    if u is None:
        return "blank"
    if u in prior:
        return "train"
    if u in conflicts:
        return "conflict"
    if u in used:
        return "duplicate"
    used.add(u)
    return "retain"


def main():
    start = time.perf_counter()
    cg = cpu()
    if any(f.exists() for f in (STORE, VIEW, TRUTH)):
        raise FileExistsError("Source already fixed")
    HOME.mkdir(parents=True, exist_ok=True, mode=0o700)
    tr, dv, vocab = earlier()
    p = source()
    n = p.metadata.num_rows
    fields = []
    answers = []
    by_mask = {}
    conflicts = set()
    select = {}
    for i, (raw, (c, writer)) in enumerate(zip(images(p), identity(p), strict=True)):
        try:
            original, img, v = inspect(raw)
        except (OSError, ValueError) as error:
            v = dict(raw=dg(raw or b""), decode_error=type(error).__name__)
        else:
            group = next(j for j in range(12) if i < ((j + 1) * n) // 12)
            if v["shape"] and c and len(c) == 1 and not c.isspace():
                if by_mask.setdefault(v["shape"], c) != c:
                    conflicts.add(v["shape"])
                if group not in select:
                    select[group] = (i, original, img)
        fields.append(dict(i=i, **v))
        answers.append(dict(i=i, label=c, writer=writer))
        if (i + 1) % 10000 == 0:
            print(i + 1, round(time.perf_counter() - start, 2))

    assert len(answers) == len(fields) == n
    kept = set()
    for v, k in zip(fields, answers, strict=True):
        k["reason"] = reason(v, k["label"], conflicts, tr, kept)
        k.update(in_dev=v.get("shape") in dv, known=k["label"] in vocab)

    def counts(rows):
        return dict(
            total=len(rows),
            different=len({r["label"] for r in rows}),
            writers=len({r["writer"] for r in rows}),
            unlisted=sum(not r["known"] for r in rows),
            dev=sum(r["in_dev"] for r in rows),
            reason=Counter(r["reason"] for r in rows),
        )

    primary = counts([k for k in answers if k["reason"] == "retain"])
    assert primary["total"] == len(kept)
    if len(select) != 12:
        raise ValueError("Not enough inspected")
    canvas = Image.new("L", (3 * 205, 4 * 106), 240)
    for j, (i, g, u) in select.items():
        assert g.size == (96, 96)
        canvas.paste(g, (5 + j % 3 * 205, 5 + j // 3 * 106))
        canvas.paste(
            Image.fromarray(255 - u).resize((96, 96), Image.Resampling.NEAREST),
            (104 + j % 3 * 205, 5 + j // 3 * 106),
        )
    canvas.save(PANEL)
    pub = dict(
        archive=ARCHIVE_PIN,
        training=BRUSH,
        script=sha(__file__),
        calibration_excluded=False,
        all=counts(answers),
        primary=primary,
        conflicted_masks=len(conflicts),
        polarities=Counter(v.get("polarity", "unknown") for v in fields),
        dimensions=Counter(f"{v.get('width')}x{v.get('height')}" for v in fields),
        original=len(set(v["raw"] for v in fields)),
        source=save_rows(VIEW, fields),
        key=save_rows(TRUTH, answers),
        contact=sha(PANEL),
        indices=[q[0] for q in select.values()],
        enough=primary["total"] >= 10000 and primary["different"] >= 1000,
        cost=receipt(cg, start),
    )
    write(STORE, pub)
    print(pub["all"], primary, sha(STORE))


if __name__ == "__main__":
    main()
