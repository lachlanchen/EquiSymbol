"""Reserve interleaved requests and cyclic exchanges without reading answers."""

import ast
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import re
import sys
from zipfile import ZipFile, ZIP_STORED

from PIL import Image, ImageOps
import pyarrow.parquet as pq
from radial.stream_folio import Glyph
from equisymbol.visual_dialogue import reading, mixed as m, ink
from research.visual_dialogue import common as c
from .download import CACHE, REVISION, SUBJECTS, E, R, W

PATTERN = re.compile(r"<image ([1-7])>")
FIELDS = [
    "id",
    "question",
    "question_type",
    "options",
    *[f"image_{i}" for i in range(1, 8)],
]
INDEX = W / "sources.jsonl.gz"
ARCHIVE = W / "requests.zip"
METHODS = ("compact", "large", "inline", "front", "donor")
READERS = ("predict", "untouched")
BASE = (
    R / "download.py",
    R / "sources.py",
    "equisymbol/visible_reply.py",
    "equisymbol/visual_dialogue/mixed.py",
    "equisymbol/visual_dialogue/reading.py",
    "equisymbol/visual_dialogue/prompt.py",
    "equisymbol/visual_dialogue/session.py",
    "equisymbol/visual_dialogue/ink.py",
    "radial/stream_exchange.py",
)


def verified(name, pin):
    if not pin or len(pin) != 64:
        raise ValueError("Need the upstream receipt")
    info = c.read(E / (name + ".json"), pin)
    c.verify(info["bindings"])
    return info


def fresh(name):
    path = E / (name + ".json")
    if path.exists():
        raise FileExistsError(path)
    return path


def subjects(pin, *, fields=FIELDS):
    source = verified("downloads", pin)
    assert (source["revision"], set(source["files"])) == (REVISION, set(SUBJECTS))
    for name in SUBJECTS:
        part = source["files"][name]
        path = c.check(CACHE / part["path"], part["sha256"])
        f = pq.ParquetFile(path)
        try:
            yield name, f.read(columns=fields, use_threads=False).to_pylist()
        finally:
            f.close()


def picture(data):
    # White-back the source once. No path accompanies the rectangle.
    if not data or not data["bytes"]:
        raise ValueError("Missing pictured source")
    b = data["bytes"]
    with Image.open(BytesIO(b)) as im:
        if im.width * im.height > ink.MAX_PIXELS or getattr(im, "n_frames", 1) != 1:
            raise ValueError("Use one bounded frame")
        source = Glyph.from_image(ImageOps.exif_transpose(im))
    return Glyph.from_image(m.rectangle(source))


def split(source):
    alternatives = ast.literal_eval(source["options"])
    if not isinstance(alternatives, (list, tuple)) or not 2 <= len(alternatives) <= 26:
        raise ValueError("Expected two to twenty-six choices")
    if not all(isinstance(option, str) for option in alternatives):
        raise ValueError("Bad choice")
    text = (
        source["question"]
        + "\n"
        + "".join(f"{chr(65+i)}. {v}\n" for i, v in enumerate(alternatives))
        + "Give only the letter of the correct choice."
    )
    fragments = PATTERN.split(text)
    placements = [int(v) for v in fragments[1::2]]
    if any("<image" in s.lower() for s in fragments[::2]):
        raise ValueError("Unknown media reference")
    return fragments[::2], placements, len(alternatives), c.identity(text)


def inventory(raw):
    records = []
    counts = Counter()
    for item in raw:
        counts["original"] += 1
        if item["question_type"] != "multiple-choice":
            counts["other_type"] += 1
            continue
        text, slots, n, question = split(item)
        if not slots:
            counts["no_picture"] += 1
            continue
        images = {}
        for j in dict.fromkeys(slots):
            value = item["image_" + str(j)]
            glyph = picture(value)
            images[j] = dict(
                digest=glyph.digest,
                encoded=c.digest(value["bytes"]),
                w=glyph.width,
                h=glyph.height,
            )
        records.append(
            dict(
                id=item["id"],
                question=question,
                n=n,
                text=text,
                slots=slots,
                images=images,
                options_pictured="<image " in item["options"],
            )
        )
        counts["enrolled"] += 1
        counts["several"] += int(len(slots) > 1)
        counts["picture_option"] += int(records[-1]["options_pictured"])
        counts["placements"] += len(slots)
    return records, counts


def swap(rows, i):
    record = rows[i]
    unavailable = {a["digest"] for a in record["images"].values()}
    for j in range(1, len(rows)):
        candidate = rows[(i + j) % len(rows)]
        distinct = {
            k for k, v in candidate["images"].items() if v["digest"] not in unavailable
        }
        if (
            distinct
            and record["id"] != candidate["id"]
            and candidate["question"] != record["question"]
        ):
            keys = [k for k in dict.fromkeys(candidate["slots"]) if k in distinct]
            ref = {
                k: keys[t % len(keys)]
                for t, k in enumerate(dict.fromkeys(record["slots"]))
            }
            return candidate, [ref[k] for k in record["slots"]]
    raise ValueError("No distinct exchange available")


def packet(item, record, slots, source):
    items = []
    for s, k in zip(item["text"][:-1], slots, strict=True):
        mark = picture(source["image_" + str(k)])
        assert mark.digest == record["images"][k]["digest"]
        items.extend((s, mark))
    q = m.splice(*items, item["text"][-1])
    data = q.assets()
    received = reading.restore(data)
    assert q == received
    unknown = [v.digest for v in m.runs(received) if isinstance(v, Glyph)]
    if unknown != [record["images"][k]["digest"] for k in slots]:
        raise ArithmeticError("Incorrect placements")
    return data["glyphs.eqg"]


def member(archive, seen, item, record, slots, source):
    try:
        data = packet(item, record, slots, source)
    except ValueError as err:
        return {"status": "unavailable", "reason": type(err).__name__}
    digest = sha256(data).hexdigest()
    if digest not in seen:
        archive.writestr(digest + ".eqg", data)
        seen.add(digest)
    return dict(status="ok", sha=digest, size=len(data))


def reserve(pin):
    t = c.start()
    output = fresh("sources")
    W.mkdir(exist_ok=True, parents=True)
    if INDEX.exists():
        raise FileExistsError(INDEX)
    stats = {}
    rows = []
    seen = set()
    with ZipFile(ARCHIVE, "x", compression=ZIP_STORED) as archive:
        for name, raw in subjects(pin):
            picks, cnt = inventory(raw)
            byid = {x["id"]: x for x in raw}
            assert len(byid) == len(raw)
            for i, item in enumerate(picks):
                other, replacements = swap(picks, i)
                real = member(
                    archive, seen, item, item, item["slots"], byid[item["id"]]
                )
                donor = member(
                    archive, seen, item, other, replacements, byid[other["id"]]
                )
                for key, v in zip(
                    ("original_failed", "donor_failed"), (real, donor), strict=True
                ):
                    cnt[key] += int(v["status"] != "ok")
                public = {
                    k: item[k]
                    for k in ("id", "question", "slots", "n", "options_pictured")
                }
                public.update(
                    subject=name,
                    original=real,
                    donor=donor,
                    donor_id=other["id"],
                    donor_slots=replacements,
                    placements=[item["images"][a] for a in item["slots"]],
                    replacements=[other["images"][a] for a in replacements],
                )
                rows.append(public)
            stats[name] = cnt
            print(name, json.dumps(cnt), flush=True)
    totals = sum(stats.values(), Counter())
    groups = len({r["question"] for r in rows})
    assert len(rows) == len({r["id"] for r in rows}) == totals["enrolled"]
    ledger = c.rows(INDEX, rows)
    assert list(c.consume(INDEX, ledger)) == rows
    with ZipFile(ARCHIVE) as archive:
        assert set(archive.namelist()) == {h + ".eqg" for h in seen}
        for h in seen:
            assert c.digest(archive.read(h + ".eqg")) == h
    prior = verified("downloads", pin)
    bindings = {**prior["bindings"], **c.pins(BASE), str(E / "downloads.json"): pin}
    print(
        c.save(
            output,
            dict(
                bindings=bindings,
                total=totals,
                subjects=stats,
                packets=len(seen),
                groups=groups,
                ledger=ledger,
                archive=c.sha(ARCHIVE),
                source=pin,
                cost=c.cost(t),
            ),
        ),
        flush=True,
    )


def inputs(pin, donor=False):
    info = verified("sources", pin)
    with ZipFile(c.check(ARCHIVE, info["archive"])) as z:
        for item in c.consume(INDEX, info["ledger"]):
            spec = item["donor" if donor else "original"]
            if spec["status"] != "ok":
                yield item, None
                continue
            data = z.read(spec["sha"] + ".eqg")
            assert c.digest(data) == spec["sha"]
            yield item, data


if __name__ == "__main__":
    reserve(*sys.argv[1:])
