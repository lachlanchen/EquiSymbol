"""Independently re-address both cells and recover the page and distractor controls."""

from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import time
import fitz
import numpy as np
from PIL import Image, ImageDraw
from research.stream_entry_inventory import BOOKS, PUBLIC, PRIVATE, source, editorial, PLAN
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt


def pixels(a):
    return sha256(f"{a.shape[1]},{a.shape[0]}:".encode() + a.tobytes()).hexdigest()


def replay(pin):
    tic = time.perf_counter()
    cg = cpu()
    path = PUBLIC / "inventory.json"
    out = PUBLIC / "physical.json"
    assert sha(path) == pin and not out.exists()
    counts = read(path)
    assert counts["policy_sha256"] == sha(PLAN)
    files = {}
    for b in BOOKS:
        assert counts["inputs"][b] == sha(source(b)) and counts["inputs"][b + "-editorial"] == sha(
            editorial(b)
        )
        with editorial(b).open() as f:
            files[b] = list(map(json.loads, f))
    seen = set()
    sheets = []
    pairs = set()
    cropped = set()
    total = Counter()
    details = PRIVATE / "review"
    details.mkdir(exist_ok=True)
    for split, nums in [("fit", range(2, 17)), ("dev", [1]), ("test", [0])]:
        rows = PRIVATE / (split + ".json")
        assert sha(rows) == counts["ledgers"][split]
        pages = read(rows)
        assert all(p["page"] % 17 in nums for p in pages)
        seq = [(p, r) for p in pages for r in p["rows"]]
        assert not (seen & {r["word"] for p, r in seq})
        for i, (p, r) in enumerate(seq):
            if split != "fit":
                assert r["word"] not in seen
                rp = r["missing"]
                ring = seq[i + 1 :] + seq[:i]
                opts = [
                    (q, t)
                    for q, t in ring
                    if q["book"] == p["book"] and q["page"] != p["page"] and t["word"] not in p["heads"]
                ]
                opts.sort(key=lambda qt: abs(len(qt[1]["word"]) - len(r["word"])))
                if opts:
                    q, t = opts[0]
                    assert rp == dict(page=q["page"], index=t["index"], word=t["word"])
                    total["missing_queries"] += 1
                else:
                    assert rp is None
            seen.add(r["word"])
        for b in BOOKS:
            target = [p for p in pages if p["book"] == b]
            assert len(target) == counts["counts"][split][b]["pages"]
            assert sum(len(p["rows"]) for p in target) == counts["counts"][split][b]["queries"]
            with fitz.open(source(b)) as doc:
                for j, p in enumerate(target):
                    n = p["page"]
                    assert (b, n) not in pairs
                    pairs.add((b, n))
                    assert len(p["rows"]) >= 2
                    if split == "fit":
                        cache = PRIVATE / "fit" / f"{b}-{n}.npy"
                        assert sha(cache) == p["cache_sha256"]
                    for r in p["rows"]:
                        raw = files[b][r["index"]]
                        assert raw["source_page"] == n and raw["headword"] == r["word"]
                        assert raw["cell_bboxes"] == [r["left"], r["right"]]
                        total["printed_addresses"] += 1
                    if j and split == "fit":
                        continue
                    sheet = doc.load_page(n - 1)
                    scale = 1600 / sheet.rect.width
                    rendered = sheet.get_pixmap(matrix=fitz.Matrix(scale, scale), colorspace=fitz.csGRAY)
                    a = np.frombuffer(rendered.samples, np.uint8).reshape(
                        rendered.height, rendered.width
                    )
                    assert list(a.shape[::-1]) == p["size"] and pixels(a) == p["pixels"]
                    total["rendered"] += 1
                    if not j:
                        vis = Image.fromarray(a).convert("RGB")
                        ink = ImageDraw.Draw(vis)
                        if split == "fit":
                            z = vis.convert("L").resize((640, 1024), Image.Resampling.LANCZOS)
                            assert np.array_equal(np.array(z), np.load(cache, allow_pickle=False))
                    for row in p["rows"]:
                        for lane, which, color in [
                            ("left", "heading", "blue"),
                            ("right", "answer", "green"),
                        ]:
                            x, y, r, s = (
                                math.floor(f * g)
                                for f, g in zip(row[lane], a.shape[::-1] * 2, strict=True)
                            )
                            tile = a[y:s, x:r]
                            assert pixels(tile) == row[which]
                            assert np.any(tile < 128)
                            cropped.add(row[which])
                            total["verified_crops"] += 1
                            if not j:
                                ink.rectangle((x, y, r - 1, s - 1), outline=color, width=3)
                    if not j:
                        vis.thumbnail((650, 1060))
                        f = details / (split + "-" + b + ".png")
                        vis.save(f)
                        sheets.append(dict(split=split, book=b, png=sha(f)))
            print(split, b, len(target), flush=True)
    result = dict(
        inventory=pin,
        program=sha(Path(__file__)),
        totals=total,
        distinct_crops=len(cropped),
        review_pages=sheets,
        cost=receipt(cg, tic),
    )
    write(out, result)
    print(dict(total), flush=True)


if __name__ == "__main__":
    replay(sys.argv[1])
