"""Recover source addresses and the complete new camera inventory independently."""

import sys
import time
from collections import Counter
from hashlib import blake2b, sha256
from pathlib import Path
import freetype as ft
import numpy as np
import cv2
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, write, sha
from research.stream_exam_kit import load_rows
from research.stream_writing_faces import PUB, FILES, location
from research.stream_writing_inventory import TRAIN, DATA, DEV, OLD, MORE, LETTERS, REC, ARCHIVE, INSPECT

CHECK = PUB / "replay.json"


def draw(face, gid):
    face.load_glyph(gid, ft.FT_LOAD_NO_HINTING | ft.FT_LOAD_NO_BITMAP)
    face.glyph.render(ft.FT_RENDER_MODE_NORMAL)
    b = face.glyph.bitmap
    if b.width == 0 or b.rows == 0 or max(b.width, b.rows) > 260:
        return
    gray = 255 - np.pad(np.array(b.buffer, dtype="u1").reshape(b.rows, b.pitch)[:, : b.width], 48)
    bottom, top = np.quantile(gray, [0.002, 0.998])
    if top - bottom < 12:
        bottom, top = float(gray.min()), float(gray.max())
    if top - bottom < 8:
        return
    x = 1 - np.clip((gray.astype(np.float32) - float(bottom)) / max(float(top - bottom), 24), 0.0, 1.0)
    ii, jj = np.nonzero(x > 0.38)
    if not len(ii):
        return
    crop = x[ii.min() : ii.max() + 1, jj.min() : jj.max() + 1]
    s = 42 / max(crop.shape)
    h, w = [max(1, round(q * s)) for q in crop.shape]
    sample = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    result = np.zeros((48, 48), "u1")
    y, x = (48 - h) // 2, (48 - w) // 2
    result[y : y + h, x : x + w] = np.rint(np.clip(sample, 0.0, 1.0) * 255)
    m = cv2.resize(result, (32, 32), interpolation=cv2.INTER_AREA)
    return blake2b(np.packbits(m > 109).tobytes(), digest_size=16).hexdigest(), sha256(
        result.tobytes()
    ).hexdigest()


def main(pin):
    clock = time.perf_counter()
    cg = cpu()
    if not __debug__ or sha(MORE) != pin or CHECK.exists():
        raise ValueError("require the unique material digest")
    h = read(MORE)
    assert h["old"] == OLD == sha(DATA) and h["upstream"] == sha(FILES)
    for key in [REC, ARCHIVE, INSPECT]:
        assert sha(key) == h["files"][key.name]
    files = read(DATA)["files"]
    assert sha(LETTERS) == files[LETTERS.name]
    labels = read(LETTERS)
    seen = {r["shape"] for r in load_rows(TRAIN, files[TRAIN.name])}
    held = {r["shape"] for r in load_rows(DEV, files[DEV.name])}
    assert len(seen) == 488508 and len(held) == 9055
    stats = []
    records = []
    unique = {}
    for spec in read(FILES)["files"]:
        if not spec["file"].endswith(".ttf"):
            continue
        file = location(spec["upstream"], spec["file"])
        assert sha(file) == spec["sha256"]
        face = ft.Face(str(file))
        face.set_char_size(0, 96 * 64, 72, 72)
        face.select_charmap(ft.FT_ENCODING_UNICODE)
        limit = Counter()
        for lid, c in enumerate(labels):
            gid = face.get_char_index(ord(c))
            if gid == 0:
                limit["outside"] += 1
                continue
            v = draw(face, gid)
            if v is None:
                limit["blank"] += 1
                continue
            k, raw = v
            records.append(dict(label=lid, c=c, face=len(stats), gid=gid, shape=k, raw=raw))
            if unique.setdefault(k, lid) != lid:
                unique[k] = -1
        stats.append(limit)
        print(file.name, len(records), round(time.perf_counter() - clock, 2), flush=True)
    accepted = set()
    ledger = load_rows(REC, h["files"][REC.name])
    with ARCHIVE.open("rb") as f:
        for r in records:
            u = r["shape"]
            if u in seen:
                why = "earlier"
            elif u in held:
                why = "dev"
            elif unique[u] < 0:
                why = "conflict"
            elif u in accepted:
                why = "duplicate"
            else:
                accepted.add(u)
                assert next(ledger) == r
                assert sha256(f.read(2304)).hexdigest() == r["raw"]
                why = "add"
            stats[r["face"]][why] += 1
        assert not f.read(1) and next(ledger, None) is None
    assert stats == h["sources"] and len(accepted) == h["drawings"] and sha(MORE) == pin
    ids = {unique[k] for k in accepted}
    assert h["classes"] == len(ids)
    write(
        CHECK,
        dict(
            supplement=pin,
            program=sha(Path(__file__)),
            painted=len(records),
            checked=len(accepted),
            classes=len(ids),
            faces=len(stats),
            cost=receipt(cg, clock),
        ),
    )
    print("replayed", sha(CHECK))


if __name__ == "__main__":
    main(sys.argv[1])
