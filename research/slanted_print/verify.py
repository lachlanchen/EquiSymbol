"""Verify both folds and the scan outputs against input pixels, before scoring."""

from collections import Counter
from io import BytesIO
import math
import sys
from zipfile import ZipFile

from PIL import Image
from equisymbol.paired_stream import PairedStrip
from research.open_reading import reserve as r, emit as prior, grade as ink
from research.receipt_transfer import study as natural
from . import emit, reserve as a, study as s
from .study import c, old


def matching(box, source, width, height, delta):
    """Recover the complete inverse on this interval by enumeration.
    Floor division also handles negative displacements at half rows."""
    x, y, u, v, key, sep = box
    x1, y1, u1, v1, key1, sep1, *anchor = source
    assert (x, u, key, sep) == (x1, u1, key1, sep1)
    assert 0 <= x < u <= width and 0 <= y < v <= height + abs(delta)
    assert 0 <= y1 < v1 <= height
    w = width - 1
    if delta:
        shifts = [(2 * delta * k + w) // (2 * w) - min(0, delta) for k in range(x, u)]
        start = max(0, min(y - i for i in shifts))
        end = min(height, max(v - i for i in shifts))
    else:
        start, end = y, v
    if start >= end:
        assert sep and anchor == [1] and v1 == y1 + 1 and y1 == min(height - 1, start)
        return 1
    assert not anchor and (start, end) == (y1, v1)
    return 0


class Verify:
    def __init__(self, panel):
        look = ink.Ink(panel, None, None)
        self.codec = look.codec
        self.letters = look.letters
        self.index = look.index
        self.tracked = set()
        self.count = Counter()

    def profile(self, rec, side, image, arm):
        if rec is None:
            return
        n = rec["count"]
        assert n == len(rec["keys"]) == len(rec["text"]) == len(rec["cuts"])
        assert rec["keys"] == [self.index.get(x, 95) for x in rec["text"]]
        assert rec["unknown"] == rec["keys"].count(95)
        # "print" is the published upright arm. Neither baseline uses tilt.
        if arm in ("plain", "print"):
            assert "tilt" not in rec
            delta = 0
        else:
            tilt = rec["tilt"]
            delta = tilt["d"]
            assert isinstance(delta, int) and abs(delta) <= image.width * 0.17
            if arm == "auto" and delta:
                assert tilt["best"] == delta and abs(delta) >= 3
                assert min(tilt["train"], tilt["confirm"]) >= 1.045
        source = rec["cuts"]
        cuts = rec.get("aligned") or source
        assert (not delta) == (not rec.get("aligned"))
        for i, (before, after) in enumerate(zip(cuts, source, strict=True)):
            self.count["padded_separator"] += matching(
                before, after, *image.size, delta
            )
            self.count["evaluated_" + side + "_cuts"] += 1
            k = after[4]
            assert 0 <= k < len(self.letters) and (k == 95 or rec["keys"][i] == k)
            assert after[5] in (0, 1) and (not after[5] or k == 0)

    def test(self, row, page, question, packets):
        arm = row["arm"]
        p, q = row["p"], row["q"]
        self.profile(p, "page", page, arm)
        if question is not None:
            self.profile(q, "query", question, arm)
        else:
            assert q is None
        self.count["requests"] += 1
        if row["status"] == "unavailable":
            assert "packet" not in row and row["stage"] in (
                "page",
                "question",
                "interval",
            )
            self.count["refused"] += 1
            return
        assert row["status"] == "chosen"
        k = row["packet"]
        blob = packets.read(k + ".eqr")
        assert c.digest(blob) == k
        self.tracked.add(k)
        field = PairedStrip.loads(blob)
        self.count["packets"] += 1
        assert field.original.fingerprint == row["source"]
        assert field.reading.fingerprint == row["view"]
        i, j = row["first"], row["end"]
        assert 0 <= i < j <= p["count"] and j - i == len(field)
        assert row["answer"] == p["text"][i:j]
        assert row.get("marks", len(field)) == len(field)
        if question is None:
            assert i == 0 and j == p["count"]
        else:
            assert (
                p["count"] + q["count"] <= 960
                and j - i <= 96
                and row["logMass"] <= 1e-5
            )
        cell = self.codec.alphabet.spelling.cell
        for t, (x, y) in enumerate(
            zip(field.original.cells, field.reading.cells, strict=True), i
        ):
            left, top, right, bottom, ident, *_ = p["cuts"][t]
            pix = page.crop((left, top, right, bottom)).convert("RGBA")
            assert pix.size == (x.width, x.height) and pix.tobytes() == x.rgba
            expect = x if ident == 95 else cell(self.letters[ident])
            assert expect.rgba == y.rgba and (expect.width, expect.height) == (
                y.width,
                y.height,
            )
            assert (self.codec.known(y) or "\ufffc") == p["text"][t]
            self.count["anonymous"] += int(ident == 95)
            self.count["marks"] += 1


def merged(record, rows):
    """Derive the complete source-keyed roster independently of emission order."""
    tilted, extra, receipts = {}, {}, {}
    for v in rows:
        if v["category"] == "tilted":
            tilted[v["pid"], v["side"], v["arm"]] = v
        elif v["category"] == "upright":
            extra[v["pid"], v["side"]] = v
        else:
            assert v["category"] == "scan"
            receipts[v["ordinal"], v["arm"]] = v
    assert len(tilted) + len(extra) + len(receipts) == record["total"] == len(rows)
    return tilted, extra, receipts


def check_tilted(record, obs, panel, v, packets):
    hits = 0
    with ZipFile(s.file(record, a.IMAGES)) as images:
        keys = set()
        for (x, parts), declared in zip(
            a.addresses(panel), record["cases"], strict=True
        ):
            assert x == declared
            photos = []
            for info, blob in parts:
                assert c.digest(blob) == info["sha"]
                key = info["sha"] + ".png"
                assert images.read(key) == blob
                keys.add(key)
                with Image.open(BytesIO(blob)) as im:
                    photos.append(im.copy())
            for i in range(2):
                for arm in emit.ARMS:
                    row = obs.pop((x["pid"], i, arm))
                    if arm == "known":
                        for name, t in (("p", 0), ("q", i + 1)):
                            if row[name] is not None:
                                meta = x["inputs"][t]
                                assert row[name]["tilt"]["d"] == round(
                                    (meta["width"] - 1)
                                    * math.tan(math.radians(meta["angle"]))
                                )
                    assert row["lang"] == x["lang"]
                    v.test(row, photos[0], photos[i + 1], packets)
                    hits += 1
        assert len(images.namelist()) == len(keys)
    assert not obs
    return hits


def legacy(receipt):
    earlier = old.read("outputs", receipt["original"])
    assert earlier["reservation"] == s.PAGES and earlier["export"] == s.EXPORTED
    old_rows = {
        (x["pid"], x["side"]): x
        for x in old.rows(earlier, prior.LOG)
        if x["arm"] == "print"
    }
    assert len(old_rows) == 512
    return earlier, old_rows


def check_upright(out, acted, panel, v, packets):
    src, prior_rows = legacy(out)
    probe = list(s.rows(out, emit.PROBES))
    profiles = {x["sha"]: x for x in probe}
    assert len(profiles) == len(probe) == out["profiles"]
    assert set(profiles) == {d for row in panel["cases"] for d in a.labels(row)}
    first = set()
    count = Counter()
    with ZipFile(old.file(panel, r.PAGES)) as picture, ZipFile(
        old.file(src, prior.INK)
    ) as previous:
        for page in panel["cases"]:
            rank = page["lang"] not in first
            first.add(page["lang"])
            p, *questions = a.labels(page)
            for i, q in enumerate(questions):
                key = page["pid"], i
                images = [emit.open_page(picture, k) for k in (p, q)]
                ref = prior_rows.pop(key)
                assert ref["inputs"] == ["i" + p, "i" + q]
                v.test(ref, *images, previous)
                changed = any(profiles[k]["d"] != 0 for k in (p, q))
                if rank or changed:
                    row = acted.pop(key)
                    assert (
                        row["changed_coordinates"] == changed and row["arm"] == "auto"
                    )
                    v.test(row, *images, packets)
                    for name, address in (("p", p), ("q", q)):
                        if row[name] is not None:
                            assert row[name]["tilt"]["d"] == profiles[address]["d"]
                    if not changed:
                        for k in (
                            "status",
                            "first",
                            "end",
                            "source",
                            "view",
                            "answer",
                            "runs",
                            "logMass",
                        ):
                            assert ref.get(k) == row.get(k)
                        count["same_path"] += 1
                    else:
                        count["changed"] += 1
                else:
                    count["reused"] += 1
    assert not acted and not prior_rows
    assert count.total() == 512
    return dict(count)


def main(pin):
    t, b = s.begin(
        "verification",
        s.R / "verify.py",
        s.R / "emit.py",
        s.R / "reserve.py",
        old.R / "grade.py",
        old.R / "reserve.py",
        old.R / "emit.py",
        natural.R / "study.py",
        "equisymbol/paired_stream.py",
        *s.TILES,
        c.check(s.path("outputs"), pin),
    )
    out = s.read("outputs", pin)
    doc = s.read("reservation", out["reservation"])
    logged = list(s.rows(out, emit.RESULTS))
    tot = Counter(x["category"] + "_" + x["arm"] + "_" + x["status"] for x in logged)
    assert tot == out["counts"]
    panel = old.read("reservation", doc["parent"])
    tilted, extra, receipts = merged(out, logged)
    v = Verify(panel)
    with ZipFile(s.file(out, emit.PACKETS)) as packets:
        assert len(packets.namelist()) == out["packets"]
        assert {
            k + ".eqr" for k in (x["packet"] for x in logged if "packet" in x)
        } == set(packets.namelist())
        hits = check_tilted(doc, tilted, panel, v, packets)
        for (meta, image), z in zip(a.vendors(), doc["vendors"], strict=True):
            assert z == meta
            for arm in emit.NATURAL:
                row = receipts.pop((meta["ordinal"], arm))
                if image.width * image.height > 16_000_000:
                    assert row["status"] == "unavailable" and row["stage"] == "page"
                    assert row["error"] == "Choose an image up to 16 megapixels."
                v.test(row, image, None, packets)
        assert not receipts
        controls = check_upright(out, extra, panel, v, packets)
    assert v.count["requests"] == out["total"] + 512
    assert v.count["packets"] == v.count["requests"] - v.count["refused"]
    s.finish(
        "verification",
        t,
        b,
        reservation=out["reservation"],
        outputs=pin,
        legacy=s.OLD_OUTPUT,
        upright=controls,
        visits=dict(v.count),
        unique=len(v.tracked),
        tilted=hits,
        scans=len(doc["vendors"]) * 2,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
