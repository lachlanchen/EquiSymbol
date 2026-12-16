"""All original screenshots, followed by independent raw crop and slot checks."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import subprocess
import sys

import numpy as np
from PIL import Image
from radial.stream_folio import Glyph
from research.line_eye import sources
from research.line_eye.measures import digest as visual
from research.stream_exam_kit import save_rows
from . import inventory as inv
from .inventory import LOCAL, PUBLIC, HERE, N, read, sha, write, bounds, receipt, paths, digest

CODE = HERE / "streams.cjs"
FREEZE = PUBLIC / "freeze.json"
ROWS = LOCAL / "streams.jsonl.gz"
CLOCKS = LOCAL / "clocks.json"
ARMS = ("direct", "approximate", "certified", "exhaustive")


def bindings(index):
    inv.immutable(index)
    return paths(
        __file__,
        CODE,
        inv.INDEX,
        sources.__file__,
        sources.BROWSER,
        "research/line_eye/measures.py",
        "research/stream_exam_kit.py",
    )


def originals():
    # Never decode a transcript or answer. Validate member hashes and preserve source order.
    for case, raw in sources.impressions(inv.SOURCE):
        if case["split"] != "test":
            continue
        with Image.open(BytesIO(raw)) as im:
            assert im.mode == "RGB" and im.height == case["height"]
            yield case, im.convert("RGBA")


def material(tmp, images):
    counts = Counter()
    desk = []
    for i, (case, g) in enumerate(images):
        group = (case["language"], case["face"])
        counts[group] += 1
        desk.append(dict(width=g.width, height=g.height, selected=counts[group] <= 16))
        (tmp / ("raw-" + str(i))).write_bytes(g.tobytes())
    write(tmp / "images.json", desk)
    return desk, counts


def run(tmp, bank, limit):
    subprocess.run(["node", CODE, bank, tmp, str(limit)], check=True, timeout=2960)
    clocks = read(tmp / "clocks.json")
    raw = [json.loads(x) for x in (tmp / "outputs.jsonl").read_text().splitlines()]
    return clocks, raw


def physical(blob):
    @lru_cache(maxsize=N + 2)
    def slot(k):
        assert isinstance(k, int) and not isinstance(k, bool) and 0 <= k <= N
        offset = 256 * (k - 1 if k else N)
        v = np.frombuffer(blob[offset : offset + 256], dtype="u1")
        y = np.unpackbits(v).reshape(-1, 2) @ np.array([170, 85], dtype="u1")
        rgba = np.repeat(y[:, None], 4, axis=1)
        rgba[:, 3] = 255
        return bytes.fromhex(Glyph(32, 32, rgba.tobytes()).digest)

    return slot


def chosen(h, arm):
    if arm == "direct" or not h["reply"]:
        return h["direct"]
    k = h["reply"][arm]["slot"]
    return h["direct"] if k is None else k


def stream(doc, arm, slot):
    return [
        bytes.fromhex(h["crop"]) if (k := chosen(h, arm)) is None else slot(k)
        for h in doc.get("hits", [])
    ]


def check_row(doc, g, slot, limit):
    assert digest(g.tobytes()) == doc["rgba"] and doc["detection"] >= 0
    if "absent" in doc:
        assert doc["absent"] in ("No horizontal ink", "Expected 1 to 1,024 measured cells")
        assert not set(ARMS).intersection(doc) and "hits" not in doc
        return
    assert doc["client"] >= 0 and doc["comparison"] >= 0 and doc["hits"]
    requested = empty = encoded = 0
    diff = []
    for j, h in enumerate(doc["hits"]):
        assert j == h["i"] and 0 <= h["confidence"] <= 1 and h["errors"] in [-1, 0, 1, 2]
        a, b, c, d = h["box"]
        assert 0 <= a < c <= g.width and 0 <= b < d <= g.height
        cut = Glyph.from_image(g.crop((a, b, c, d)))
        assert cut.digest == h["crop"]
        k = h["direct"]
        if k is not None:
            slot(k)
        review = k != 0 and (k is None or h["confidence"] < 0.9 or h["errors"] == 2)
        assert review == h["review"]
        reply = h["reply"]
        if review:
            requested += 1
            if reply is None:
                assert inv.mask(cut) is None
                empty += 1
            else:
                assert reply["certified"] == reply["exhaustive"]
                assert 0 <= reply["minimumSlack"] <= 4
                assert 0 <= reply["encoded"] <= reply["checked"] <= reply["possible"] <= limit
                assert reply["checked"] > 0
                for arm in ARMS[1:]:
                    q = reply[arm]
                    assert 0 <= q["index"] < limit and 1 <= q["ties"] <= limit
                    assert q["slot"] == (1 + q["index"] if q["ties"] == 1 else None)
                    assert abs(q["value"]) <= 1.2
                encoded += reply["encoded"]
        else:
            assert reply is None
        assert h["slot"] == chosen(h, "certified")
        if k != h["slot"]:
            diff.append(j)
    assert doc["encoded"] == encoded
    assert doc["review"] == dict(
        mode="all", total=len(diff), requested=requested, empty=empty, diff=diff
    )
    for arm in ARMS:
        assert doc[arm] == visual(stream(doc, arm, slot))
    assert doc["certified"] == doc["exhaustive"]


def check(obs, images, atlas, limit=N):
    slot = physical(atlas)
    for i, (doc, (case, g)) in enumerate(zip(obs, images, strict=True)):
        assert i == doc["i"]
        check_row(doc, g, slot, limit)
        yield dict(png=case["png"], **doc)


def verify_clocks(clocks, selection):
    choices = [k for k, d in enumerate(selection) if d["selected"]]
    expected = [(p, a) for p in range(5) for a in (["certified", "exhaustive"][:: 1 - 2 * (p % 2)])]
    for r, (p, a) in zip(clocks["measured"], expected, strict=True):
        assert (r["pass"], r["arm"]) == (p, a)
        assert choices == [v["i"] for v in r["calls"]]
        assert all(v["seconds"] >= 0 and v["encoded"] >= 0 for v in r["calls"])


def main(pin):
    t = perf_counter()
    cg = bounds(8, False)
    if any(p.exists() for p in [FREEZE, ROWS, CLOCKS]):
        raise FileExistsError("Preserve first images")
    signed = bindings(pin)
    with TemporaryDirectory(dir=LOCAL) as td:
        folder = Path(td)
        selection, counts = material(folder, originals())
        assert counts == {(j, k): 256 for j in (0, 1) for k in ("regular", "ming")}
        assert len(selection) == 1024 and sum(c["selected"] for c in selection) == 64
        detail, obs = run(folder, inv.BANK, N)
        assert len(obs) == 1024
        verify_clocks(detail, selection)
        rows = list(check(obs, originals(), (inv.BANK / "atlas").read_bytes()))
    assert bindings(pin) == signed
    save_rows(ROWS, rows)
    write(CLOCKS, detail)
    hits = [h for r in rows for h in r.get("hits", [])]
    comparisons = sum(h["reply"] is not None for h in hits)
    write(
        FREEZE,
        dict(
            schema="blind-visual-streams-1",
            index=pin,
            source=inv.SOURCE,
            bindings=signed,
            images=len(rows),
            missing=sum("absent" in r for r in rows),
            crops=len(hits),
            requested=sum(h["review"] for h in hits),
            compared=comparisons,
            intervals=N * comparisons,
            direct=sha(ROWS),
            clocks=sha(CLOCKS),
            resource=receipt(cg, t),
            cgroup_cpu=dict(line.split() for line in (cg / "cpu.stat").read_text().splitlines()),
        ),
    )
    print("FROZEN", len(rows), len(hits), sha(FREEZE), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
