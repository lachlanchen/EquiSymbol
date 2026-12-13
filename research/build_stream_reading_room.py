"""Index pre-existing first attestations for the local application. No reading or training task."""

import sys
import gzip
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from io import BytesIO
from contextlib import ExitStack

import numpy as np
import orjson
from PIL import Image
import torch
from research.stream_heritage import HISTORIC, CACHE
from research.stream_shelf import reader, PRINT, INVENTORY, read, sha, PUBLIC, write
from research.emit_stream_inline import cpu, receipt
from radial.stream_reading_room import ReadingRoom, STAGES, INDEX, ADDITIONS

OUT = Path(INDEX)
LOCAL = Path(ADDITIONS)
BITS = LOCAL / "extra.bits"
EXTRA = LOCAL / "extra.json.gz"


def main(pin):
    t = perf_counter()
    cg = cpu()
    assert __debug__ and not OUT.exists() and sha(INVENTORY) == pin
    inventory = read(INVENTORY)
    original = inventory["inputs"]
    files = inventory["files"]
    assert sha(CACHE) == original["32x32"] and sha(HISTORIC / "train.json") == original["hanziyuan"]
    LOCAL.mkdir(exist_ok=True, parents=True)
    OUT.parent.mkdir(exist_ok=True, parents=True)
    with ExitStack() as pool:
        shelves = {k: pool.enter_context(reader(k)) for k in ("fit", "dev", "test")}
        n = {k: read(PUBLIC / (k + ".json"))["counts"] for k in shelves}
        for k, s in shelves.items():
            assert s.db.execute("select count(*) from pages").fetchone()[0] == n[k]["pages"]
        extra = defaultdict(dict)

        @lru_cache(maxsize=None)
        def page(c):
            if len(c) != 1 or not c.isalpha():
                return None
            for s in shelves.values():
                p = s.lookup(c)
                if p and c == p.head:
                    return {x["stage"] for x in p.pictures if x["c"] == c}
            return None

        def eligible(c, stage):
            got = page(c)
            return got is not None and stage not in got and stage not in extra.get(c, {})

        seen = set()
        for k in ("dev", "test"):
            fp = PRINT / (k + ".jsonl")
            bp = PRINT / (k + ".bits")
            assert sha(fp) == files[fp.name] and sha(bp) == files[bp.name]
            with bp.open("rb") as f, fp.open("rb") as roll:
                for r in map(orjson.loads, roll):
                    if r["stage"] < 0:
                        continue
                    stage = STAGES[r["stage"]]
                    c = r["c"]
                    if not eligible(c, stage):
                        continue
                    f.seek(r["offset"])
                    ink = f.read(r["size"])
                    assert sha256(ink).hexdigest() == r["sha"]
                    if r["sha"] in seen or not any(ink) or all(x == 255 for x in ink):
                        continue
                    seen.add(r["sha"])
                    extra[c][stage] = dict(
                        c=c,
                        stage=stage,
                        source=r["source"],
                        link=r["link"],
                        offset=r["offset"],
                        size=r["size"],
                        sha=r["sha"],
                        archive=k,
                    )
        # Only the authenticated training addresses. Nothing enumerates reserved forms.
        pixels = torch.load(CACHE, weights_only=True, map_location="cpu")["pixels"]
        candidates = {}
        labels = defaultdict(set)
        for record in read(HISTORIC / "train.json"):
            c = record["char"]
            for g in record["glyphs"]:
                idx = g["raster_index"]
                labels[g["raster_sha256"]].add((c, g["stage"]))
                if g["stage"] in STAGES and eligible(c, g["stage"]):
                    candidates.setdefault((c, g["stage"]), []).append(
                        (g, [record["entry_id"], g["label"], idx, g["sha256"]])
                    )
        with BITS.open("xb") as out:
            for (c, stage), group in candidates.items():
                for g, link in group:
                    if len(labels[g["raster_sha256"]]) != 1:
                        continue
                    paper = np.packbits(pixels[link[2]].numpy().reshape(-1)).tobytes()
                    assert len(paper) == 128 and sha256(paper).hexdigest() == g["raster_sha256"]
                    ink = bytes(v ^ 255 for v in paper)
                    h = sha256(ink).hexdigest()
                    if h in seen or not any(ink) or all(x == 255 for x in ink):
                        continue
                    seen.add(h)
                    extra[c][stage] = dict(
                        c=c,
                        stage=stage,
                        source="hanziyuan",
                        link=link,
                        offset=out.tell(),
                        size=len(ink),
                        sha=h,
                        archive="supplement",
                    )
                    out.write(ink)
                    break
        stages = Counter()
        recovered = Counter()
        first = Counter()
        for c, items in extra.items():
            assert not set(items) & page(c)
            stages.update(items.keys())
            recovered.update(r["archive"] for r in items.values())
            first[str(bool(page(c)))] += 1
        additions = {c: [item[k] for k in STAGES if k in item] for c, item in extra.items()}
        EXTRA.write_bytes(gzip.compress(orjson.dumps(additions), mtime=0))
        counts = dict(
            pages={k: v["pages"] for k, v in n.items()},
            sources=recovered,
            stages=stages,
            new_heads=first["False"],
            more_stages=first["True"],
            additional_pictures=sum(stages.values()),
            extra_bytes=EXTRA.stat().st_size + BITS.stat().st_size,
        )
        card = dict(
            purpose="interactive",
            code=sha(__file__),
            reader=sha("radial/stream_reading_room.py"),
            inventory=pin,
            books={k: sha(PUBLIC / (k + ".json")) for k in n},
            indices={k: s.identity for k, s in shelves.items()},
            extra=sha(EXTRA),
            rasters=dict(supplement=sha(BITS), **{k: files[k + ".bits"] for k in shelves}),
            counts=counts,
            cost=receipt(cg, t),
        )
        write(OUT, card)
    print(sha(OUT), counts, flush=True)


def verify(pin):
    t = perf_counter()
    cg = cpu()
    result = OUT.with_name("check.json")
    assert __debug__ and not result.exists() and sha(OUT) == pin
    spec = read(OUT)
    assert spec["reader"] == sha("radial/stream_reading_room.py") and spec["code"] == sha(__file__)
    room = ReadingRoom.extend(reader(), Path("."), pin)
    try:
        tally = Counter()
        marked = Counter()
        for title, items in room.extra.items():
            page = room.lookup(title)
            old = next(b.lookup(title) for b in room.sources if b.lookup(title))
            assert page.head == title and page.text() == old.text() and page.group == old.group
            assert len({g["stage"] for g in page.pictures}) == len(page.pictures)
            for item in items:
                assert item in page.pictures
                with Image.open(BytesIO(room.picture(item))) as im:
                    a = np.asarray(im.convert("L"))
                ink = np.packbits((a < 128).astype(np.uint8), axis=None).tobytes()
                assert sha256(ink).hexdigest() == item["sha"]
                tally[item["archive"]] += 1
                marked[item["source"]] += 1
        assert tally == spec["counts"]["sources"]
        assert len(room.extra) == spec["counts"]["more_stages"] + spec["counts"]["new_heads"]
        assert room.lookup("") is None and room.lookup("x" * 97) is None
        write(
            result,
            dict(
                index=pin,
                verified_heads=len(room.extra),
                verified_images=sum(tally.values()),
                by_source=marked,
                by_archive=tally,
                duration=receipt(cg, t),
            ),
        )
        print(sha(result), len(room.extra), marked)
    finally:
        room.close()


if __name__ == "__main__":
    {"build": main, "verify": verify}[sys.argv[1]](sys.argv[2])
