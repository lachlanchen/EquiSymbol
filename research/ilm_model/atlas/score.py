"""Replay the paired signed visual responses. Never use an alias to repair pixels."""

from __future__ import annotations

import base64
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import struct
import sys
from time import perf_counter
from PIL import Image
import numpy as np
import torch

from radial.form_link import Link
from research.glyph_law.inputs import bounds, receipt
from research.stream_legend import sha, write
from .compile import ATLAS, PUBLIC, LOCAL, require, authenticate, EXPECTED
from .emit import FREEZE, RAW, TAGS, load_earlier_freeze
from .roster import ANSWERS, EARLIER, PARITY, ROSTER

SEED = 8126131
RESULT = PUBLIC / "result.json"
LEDGER = LOCAL / "grades.jsonl.gz"
ARMS = ("portable", *TAGS)


@lru_cache(maxsize=32768)
def cell_hash(ink):
    pixels = np.repeat((255 - np.frombuffer(ink, dtype=np.uint8))[:, None], 4, axis=1)
    pixels[:, 3] = 255
    return sha256(struct.pack("<II", 32, 32) + pixels.tobytes()).digest()


def question_hash(cells):
    return sha256(b"folio/1" + b"".join(map(cell_hash, cells))).hexdigest()


class Book:
    def __init__(self, data, relation):
        pack = json.loads(
            ATLAS.read_bytes()
            .split(b'<script type="application/json" id="pack">', 1)[1]
            .split(b"</script>", 1)[0]
        )
        names = data["names"].decode("utf8")
        self.ink = dict(
            zip(
                names,
                map(bytes, np.frombuffer(data["tiles"], dtype="u1").reshape(-1, 1024)),
                strict=True,
            )
        )
        self.hex = np.frombuffer(data["hex"], dtype="u1").reshape(16, 10, 6)
        letters = data["alphabet"].decode("utf8")
        screen = np.frombuffer(data["atlas"], dtype="u1").reshape(-1, 256)
        pixels = 255 - np.unpackbits(screen, axis=1).reshape(-1, 1024, 2) @ np.array(
            [170, 85], dtype="u1"
        )
        self.plain = dict(zip(letters, map(bytes, pixels), strict=True))
        index = {}
        for i, k in enumerate(self.ink.values()):
            index.setdefault(k, i)
        pairs = defaultdict(set)
        for c in letters:
            if c in self.ink:
                pairs[self.plain[c]].add(self.ink[c])
        self.options = dict(pairs)
        lut = np.array(
            [
                index[next(iter(pairs[k]))] if len(pairs[k]) == 1 else -2 if pairs[k] else -1
                for k in self.plain.values()
            ],
            dtype="<i4",
        )
        require(sha256(lut.tobytes()).hexdigest() == relation, "Relation differs")
        self.headers = [self.ink[t] for t in pack["labels"]]
        self.link = Link(self.headers)
        rows = pack["book"]["rows"]
        self.refs = pack["book"]["refs"]
        self.art = pack["book"]["art"]
        self.by_index = [r["fields"] for r in rows]
        self.pages = {}
        self.index = {}
        for i, r in enumerate(rows):
            for name in [r["head"], *r["names"]]:
                self.pages[name] = i
                if name not in self.ink:
                    continue
                k = self.ink[name]
                if any(k):
                    self.index[k] = i if self.index.get(k, i) == i else None

    @lru_cache(maxsize=None)
    def drawing(self, ref):
        meta = self.refs[ref]
        raw = base64.b64decode(self.art[meta["png"]], validate=True)
        require(sha256(raw).hexdigest() == meta["png"], "Drawing changed")
        with Image.open(BytesIO(raw)) as p:
            img = p.convert("RGBA")
            w, h = img.size
            rgba = np.asarray(img)
            require(
                w == h == meta.get("side", 128)
                and np.all(rgba[:, :, :3] == rgba[:, :, :1])
                and np.all(rgba[:, :, 3] == 255),
                "Expected opaque grayscale",
            )
            require(
                sha256(rgba[:, :, 0].tobytes()).hexdigest() == meta["raster"], "Unexpected illustration"
            )
            return sha256(struct.pack("<II", w, h) + img.tobytes()).hexdigest()

    @lru_cache(maxsize=None)
    def original(self, c):
        if c in self.plain:
            return self.plain[c]
        a = np.full((32, 32), 255, dtype="u1")
        a[1, 1:31] = a[30, 1:31] = a[1:31, 1] = a[1:31, 30] = 85
        for j, digit in enumerate(f"{ord(c):06x}"):
            y = 5 if j < 3 else 17
            x = 5 + 8 * (j % 3)
            a[y : y + 10, x : x + 6] = self.hex[int(digit, 16)]
        return (255 - a).tobytes()

    @lru_cache(maxsize=None)
    def resolve(self, k):
        choices = self.options.get(k, set())
        if len(choices) != 1:
            return ("ambiguous" if choices else "unlisted"), k
        v = next(iter(choices))
        return ("identical" if k == v else "converted"), v

    def group(self, text):
        raw = list(map(self.original, text))
        routes, new = zip(*map(self.resolve, raw), strict=True)
        return list(routes), dict(
            unchanged=raw, converted=list(new), portable=[self.ink[c] for c in text]
        )

    def photos(self, page, slots):
        if page is None:
            return []
        return [self.by_index[page][i] for i in slots]

    def check(self, item, info, frames):
        n = len(frames)
        j = info["position"]
        position, order, correction = self.link.decode(bytes.fromhex(info["wire"]), n)
        require(
            position == j
            and list(order) == info["slots"]
            and not any(correction)
            and self.link.encode(position, order).hex() == info["wire"],
            "Wire discrepancy",
        )
        require(
            len(info["pointer"]) == n and int(np.argmax(info["pointer"])) == j and info["stop"] is True,
            "Pointer or ending",
        )
        require(question_hash(frames) == info["question"], "Different question pixels")
        row = self.index.get(frames[j])
        require(row == info["page"], "Page discrepancy")
        photos = self.photos(row, order)
        hashes = [None if p is None else self.refs[p]["png"] for p in photos]
        require(hashes == info["returned"], "Wrong stored pictures")
        seen = [cell_hash(frames[j]).hex()]
        for slot, p in zip(order, photos):
            seen.append(cell_hash(self.headers[slot]).hex())
            if p is not None:
                seen.append(self.drawing(p))
        require(info["cells"] == seen, "Delivery pixels")
        target = self.pages.get(item["question"][item["at"]])
        desired = item["request"]
        wanted = self.photos(target, desired)
        expected = [None if p is None else self.drawing(p) for p in wanted]
        actual = [None if p is None else self.drawing(p) for p in photos]
        ok = j == item["at"]
        same = row == target and row is not None
        aligned = list(order) == desired
        plates = row is not None and actual == expected
        return dict(
            position=ok,
            heading=same,
            order=aligned,
            delivery=plates,
            whole=ok and same and aligned and plates,
            stop=info["stop"],
            missing=any(p is None for p in photos),
            rejected=row is None,
            drawings=sum(p is not None for p in photos),
            ms=info["ms"],
        )


def panel(x):
    return x["split"] + "/" + x["lang"]


def summarize(rows):
    summary = dict(n=len(rows), subjects=len({r["subject"] for r in rows}))
    for name in ARMS:
        summary[name] = {k: sum(v[name][k] for v in rows) for k in rows[0][name] if k != "ms"}
        summary[name]["median_ms"] = float(np.median([x[name]["ms"] for x in rows]))
    for label, a, b in (
        ("against_raw", "converted", "unchanged"),
        ("against_portable", "converted", "portable"),
    ):
        summary[label] = dict(
            gained=sum(v[a]["whole"] and not v[b]["whole"] for v in rows),
            lost=sum(v[b]["whole"] and not v[a]["whole"] for v in rows),
        )
    for field in ("pixels", "decisions", "full"):
        summary[field] = sum(row[field] for row in rows)
    return summary


def bootstrap(rows, rng):
    split = defaultdict(list)
    for row in rows:
        split[row["subject"]].append([int(row[k]["whole"]) for k in ARMS])
    require(len(split) == 256 and all(len(g) == 5 for g in split.values()), "Missing paired question")
    mean = np.asarray(list(split.values()), dtype=np.float64).mean(1)
    idx = rng.integers(0, len(mean), size=(10000, len(mean)))
    draws = mean[idx].mean(1)

    def summary(x, k):
        return dict(delta=float(x), interval=np.quantile(k, [0.025, 0.975]).tolist())

    return {
        arm: summary((mean[:, 2] - mean[:, i]).mean(), draws[:, 2] - draws[:, i])
        for i, arm in enumerate(ARMS[:2])
    }


def compare(book, rows):
    counts = Counter()
    earlier = json.loads(EARLIER.read_bytes())
    require(
        sha(EARLIER) == PARITY
        and earlier["roster"] == ROSTER
        and earlier["page"] == EXPECTED
        and sha(ANSWERS) == earlier["responses"],
        "Original measurements",
    )
    with gzip.open(RAW) as fresh, gzip.open(ANSWERS) as old:
        for x, n, o in zip(rows, map(json.loads, fresh), map(json.loads, old), strict=True):
            require(x["id"] == n["id"] == o["id"], "Different requests")
            routes, inputs = book.group(x["question"])
            require(routes == n["routes"] and n["unlabelled"] == len(routes), "Changed map")
            counts.update(routes)
            v = dict(portable=o, unchanged=n["unchanged"], converted=n["converted"])
            results = {t: book.check(x, v[t], inputs[t]) for t in ARMS}
            b, c = v["portable"], v["converted"]
            same = b["question"] == c["question"]
            decision = all(
                b[k] == c[k] for k in ("position", "page", "slots", "stop", "wire", "returned", "cells")
            )
            score_match = all(b[k] == c[k] for k in ("pointer", "logits", "shortcut"))
            require(not same or decision, "Changed physical response on equal input")
            r = dict(
                id=x["id"],
                subject=x["question"][x["at"]],
                group=panel(x),
                pixels=same,
                decisions=decision,
                full=decision and score_match,
                field=x["kind"],
                **results,
            )
            yield r, counts


def main(pin):
    start = perf_counter()
    torch.set_num_threads(1)
    limit = bounds(8, False)
    require(not RESULT.exists() and not LEDGER.exists(), "Existing scores")
    frozen, rows, _ = load_earlier_freeze(pin)
    mapping, data = authenticate(frozen["relation"])
    book = Book(data, mapping["enumeration"]["table"])
    results = defaultdict(list)
    all_cases = []
    for row, counts in compare(book, rows):
        results[row["group"]].append(row)
        all_cases.append(row)
    totals = {k: summarize(v) for k, v in results.items()}
    require(counts == frozen["letters"] and len(all_cases) == 6882, "Partial readback")
    require(
        totals["page/bare"]["n"] == 256
        and all(totals["page/" + k]["portable"]["whole"] == n for k, n in (("en", 1241), ("zh", 1170))),
        "Original exact scores",
    )
    rng = np.random.Generator(np.random.PCG64(SEED))
    deltas = {k: bootstrap(results["page/" + k], rng) for k in ("en", "zh")}
    passed = all(
        d["unchanged"]["interval"][0] > 0 and d["portable"]["delta"] >= -0.02 for d in deltas.values()
    )
    require(
        sha(FREEZE) == pin
        and sha(RAW) == frozen["outputs"]
        and sha(EARLIER) == PARITY
        and sha(ANSWERS) == json.loads(EARLIER.read_bytes())["responses"],
        "Stale responses",
    )
    with gzip.GzipFile(str(LEDGER), "xb", mtime=0) as out:
        for row in all_cases:
            out.write((json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode())
    expense = receipt(limit, start)
    require(expense["seconds"] < 3600 and expense["swap_bytes"] == 0, "Budget")
    write(
        RESULT,
        dict(
            schema="atlas.scoring.v1",
            freeze=pin,
            earlier=PARITY,
            delivery=sha(ANSWERS),
            script=sha(Path(__file__)),
            link=sha(Path("radial/form_link.py")),
            ledger=sha(LEDGER),
            overall=summarize(all_cases),
            groups=totals,
            delta=deltas,
            seed=SEED,
            trials=10000,
            passed=passed,
            cost=expense,
        ),
    )
    print("terminal", sha(RESULT), passed)


if __name__ == "__main__":
    main(*sys.argv[1:])
