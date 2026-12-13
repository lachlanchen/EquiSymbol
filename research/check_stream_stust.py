"""Recount from deposited columns. No model invocation."""

from collections import defaultdict, Counter
from io import BytesIO
from hashlib import blake2b, sha256
import sys
import time
import pyarrow.parquet as pq
from PIL import Image
import numpy as np
import cv2
from radial.glyph_pixels import ink_field
from radial.glyph_sign import center
from research.stream_legend import read, sha, write
from research.emit_stream_inline import cpu, receipt
from research.stream_stust import ARCHIVE, FILE, STORE, PANEL, TRUTH, VIEW, BRUSH, PUB
from research.stream_brush_data import verified
from research.stream_exam_kit import load_rows


def stamp(a):
    return sha256(a).hexdigest()


def main(pin):
    start = time.perf_counter()
    cg = cpu()
    if not __debug__ or not pin or sha(STORE) != pin or sha(ARCHIVE) != FILE:
        raise ValueError("Wrong split")
    h = read(STORE)
    assert (
        h["training"] == BRUSH
        and sha(PANEL) == h["contact"]
        and h["script"] == sha("research/stream_stust.py")
    )
    letters, rows, maps = verified(BRUSH)
    names = set(letters)
    prior = {r["shape"] for r in rows}
    assert len(prior) == 488508
    print("known masks", len(prior), len(names))
    del rows, maps
    _, dev, blocks = verified(BRUSH, development=True)
    old = {r["shape"] for r in dev}
    del dev, blocks
    seen = set()
    exact = set()
    by_label = defaultdict(set)
    by_shape = defaultdict(list)
    rows = load_rows(VIEW, h["source"])
    keys = load_rows(TRUTH, h["key"])
    pqfile = pq.ParquetFile(ARCHIVE)
    answer = []
    images = 0
    positives = 0
    invalid = 0
    blocks = {}
    count_masked = 0

    def original():
        for i in range(pqfile.num_row_groups):
            for a in pqfile.read_row_group(i, use_threads=False).to_batches(128):
                for k in a.to_pylist():
                    yield k

    for i, (item, row, key) in enumerate(zip(original(), rows, keys, strict=True)):
        blob = item["image"]
        lab = item["character"]
        assert row["i"] == i == key["i"] and lab == key["label"] and item["writer_id"] == key["writer"]
        assert row["raw"] == stamp(blob) and len(blob) == row["byte_count"]
        im = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_UNCHANGED)
        assert im.shape == (96, 96) and np.uint8 == im.dtype and stamp(im) == row["gray"]
        assert row["height"] == row["width"] == 96
        exact.add(row["raw"])
        seen.add(row["gray"])
        with Image.open(BytesIO(blob)) as f:
            assert f.mode == "L" and f.format == "PNG" and f.tobytes() == im.tobytes()
        a = center(ink_field(Image.fromarray(im)))
        mask = None
        if a is not None:
            small = cv2.resize(a[0], (32, 32), interpolation=cv2.INTER_AREA)
            mask = blake2b(np.packbits(small > 109).tobytes(), digest_size=16).hexdigest()
            assert row["prepared"] == stamp(a[0])
        assert mask == row["shape"]
        assert key["known"] == (lab in names)
        assert key["in_dev"] == (mask in old)
        if mask in old:
            count_masked += 1
        if len(lab or "") != 1 or not lab.strip():
            assert key["reason"] == "no_label"
            invalid += 1
        elif a is None:
            assert key["reason"] == "blank"
        else:
            block = ((i + 1) * 12 - 1) // pqfile.metadata.num_rows
            blocks.setdefault(block, i)
            by_label[mask].add(lab)
            by_shape[mask].append(i)
        answer.append(key)
        images += 1
    assert list(blocks.values()) == h["indices"]
    assert len(exact) == h["original"] and h["all"]["dev"] == count_masked
    for mask, indices in by_shape.items():
        for j, i in enumerate(indices):
            k = answer[i]
            if mask in prior:
                status = "train"
            elif len(by_label[mask]) != 1:
                status = "conflict"
            elif j == 0:
                status = "retain"
                positives += 1
            else:
                status = "duplicate"
            assert status == k["reason"]
    for token, selected in [
        ("all", answer),
        ("primary", [a for a in answer if a["reason"] == "retain"]),
    ]:
        assert h[token] == dict(
            total=len(selected),
            different=len({a["label"] for a in selected}),
            writers=len({a["writer"] for a in selected}),
            unlisted=sum(not a["known"] for a in selected),
            dev=sum(a["in_dev"] for a in selected),
            reason=Counter(a["reason"] for a in selected),
        )
    assert positives == h["primary"]["total"] and h["all"]["total"] == images
    out = PUB / "verify.json"
    if out.exists():
        raise FileExistsError(str(out))
    write(
        out,
        dict(
            inventory=pin,
            program=sha(__file__),
            images=images,
            different_pixels=len(seen),
            labels_without_one_character=invalid,
            kept=positives,
            matched_blocks=12,
            prior=len(prior),
            calibration=len(old),
            cost=receipt(cg, start),
        ),
    )
    print("verified", sha(out))


if __name__ == "__main__":
    main(sys.argv[1])
