"""Recount grouped page addresses and render private training-only inspection sheets."""

from collections import Counter, defaultdict
import hashlib
import sys
import time
import unicodedata
from PIL import Image, ImageDraw
import cv2
import numpy as np
import pyarrow.parquet as pq
from research.stream_manuscript_sources import MANIFEST, ROOT, PUB, location, SPLITS
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

OUT = PUB / "verification.json"


def h(v):
    return hashlib.sha256(v).hexdigest()


def verify(pin):
    start = time.perf_counter()
    cg = cpu()
    assert __debug__ and sha(MANIFEST) == pin and not OUT.exists()
    d = read(MANIFEST)
    assert sha(PUB / "sources.json") == d["archive"]
    file = location("han-nom")
    assert sha(file) == read(PUB / "sources.json")["archives"]["han-nom"]["sha256"]
    assignments = d["assignment"]
    groups = defaultdict(set)
    sizes = defaultdict(Counter)
    slugs = []
    dup = {}
    sheets = []
    first = set()
    panel = Image.new("RGB", (4 * 352, 2 * 338), "#ddd")

    def source():
        x = pq.read_table(file, use_threads=False)
        for batch in x.to_batches(7):
            yield from batch.to_pylist()

    for n, (r, entry) in enumerate(zip(source(), assignments, strict=True)):
        slug = r["slug"]
        slugs.append(slug)
        raw = r["image"]["bytes"]
        bg = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        mat = cv2.cvtColor(bg, cv2.COLOR_BGRA2RGBA if bg.ndim == 3 else cv2.COLOR_GRAY2RGBA)
        height, width = mat.shape[:2]
        assert [width, height] == entry["size"] == [r["width"], r["height"]]
        digest = h(width.to_bytes(4, "little") + height.to_bytes(4, "little") + mat.tobytes())
        assert entry["rgba"] == digest and entry["source"] == h(raw) and entry["row"] == n
        assert entry["original"] == dup.setdefault(digest, n)
        group = entry["split"]
        groups["rgba/" + digest].add(slug)
        text = "".join(c for c in unicodedata.normalize("NFKC", r["raw_text"] or "") if not c.isspace())
        if len(text) >= 32:
            groups["text/" + text].add(slug)
        if entry["original"] != n:
            continue
        stat = sizes[group]
        chars = r["chars"]
        stat.update(
            pages=1,
            glyphs=len(chars),
            columns=len(r["columns"]),
            scalar=sum(len(c["text"]) == 1 for c in chars),
            uncertain=sum(bool(c["uncertain"]) for c in chars),
            scalar_high=sum(len(c["text"]) == 1 and ord(c["text"]) > 65535 for c in chars),
        )
        assert all(c["offset"] < u["offset"] for c, u in zip(chars, chars[1:]))
        for c in chars + r["columns"]:
            a, b, w, t = c["bbox_px"]
            assert a >= 0 and b >= 0 and 0 < w <= width - a and 0 < t <= height - b
        if group == "train" and slug not in first:
            base = Image.fromarray(mat).convert("RGB")
            ink = ImageDraw.Draw(base)
            for j, c in enumerate(chars):
                a, b, w, t = c["bbox_px"]
                ink.rectangle([a, b, a + w - 1, b + t - 1], outline="#c41e25" if j < 5 else "#278487")
            base.thumbnail((350, 308))
            l = 352 * (len(first) % 4)
            top = 338 * (len(first) // 4)
            panel.paste(base, (l, top))
            ImageDraw.Draw(panel).text(
                (l + 5, top + 310), f"row {n}   {len(chars)} labels", fill="black"
            )
            first.add(slug)
            sheets.append(n)
    subsets = [{slug} for slug in sorted(set(slugs))]
    for linked in groups.values():
        if len(linked) > 1:
            share = [g for g in subsets if linked & g]
            subsets = [g for g in subsets if g not in share] + [set.union(*share)]
    subsets.sort(key=lambda g: h(("stream-manuscript-group/1/" + min(g)).encode()))
    assert len(subsets) == 14
    for entry, slug in zip(assignments, slugs, strict=True):
        index = next(i for i, q in enumerate(subsets) if slug in q)
        assert entry["split"] == ("test" if index < 4 else "dev" if index < 6 else "train")
        assert entry["group"] == h(("stream-manuscript-group/1/" + min(subsets[index])).encode())
    for s in SPLITS:
        for k, v in sizes[s].items():
            assert d["splits"][s][k] == v
    assert len(sheets) == 8
    out = ROOT / "geometry.png"
    panel.save(out)
    write(
        OUT,
        dict(
            inventory=pin,
            program=sha(__file__),
            counts=sizes,
            distinct=len(dup),
            components=len(subsets),
            training=sheets,
            geometry=sha(out),
            cost=receipt(cg, start),
        ),
    )
    print("verified", sha(OUT))


if __name__ == "__main__":
    verify(*sys.argv[1:])
