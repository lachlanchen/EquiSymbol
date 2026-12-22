"""Original order and whole-image exposure before any test answer join."""

from __future__ import annotations

from collections import Counter
from io import BytesIO
from importlib.metadata import version
import json
import re
import sys
from zipfile import ZipFile
from PIL import Image
from equisymbol.visual_dialogue import ink, reading, shared_reader
from research.visual_reconsideration import source as earlier
from research.word_binding import source as reader
from . import study as s, edition
from .study import c

BASE = {
    "id",
    "image",
    "image_id",
    "member",
    "source",
    "rgb",
    "size",
    "orientation",
    "question",
    "language",
    "ordinal",
    "split",
    "print",
    "compact",
    "natural",
}
TEST = BASE | {"donor", "exposure"}
TRAIN = BASE | {"target", "rectangle", "held"}


def language(question):
    return "zh" if any(0x4E00 <= ord(char) <= 0x9FA5 for char in question) else "en"


def question_fields(pairs):
    return {k: v for k, v in pairs if k not in ("answer", "evidence")}


def projection(raw, split):
    if split not in s.PRIVATE:
        raise ValueError("Use a published split")
    out = json.loads(
        raw, object_pairs_hook=question_fields if split == "test" else None
    )
    keys = {"question", "question_id"}
    if split == "train":
        keys.update(("answer", "evidence"))
    if not isinstance(out, list) or any(
        set(x) != {"id", "image", "annotation"}
        or not x["annotation"]
        or any(set(q) != keys for q in x["annotation"])
        for x in out
    ):
        raise ValueError("Unexpected question layout")
    return out


def typed(text, small=False):
    return reading.take(text if small else text + shared_reader.SUFFIX)


def ask(question, small=False):
    q = typed(question, small)
    if q.spelling() != (question if small else question + shared_reader.SUFFIX):
        raise ValueError("Spelling changed")
    return q


def picture(raw):
    # Stored pixel coordinates, matching the EST evidence. Ignore presentation metadata.
    with Image.open(BytesIO(raw)) as img:
        # An MPO can wrap one complete primary JPEG and a stale index to an
        # auxiliary frame. The dataset's coordinates refer to the ordinary
        # JPEG surface. Require the default frame and fully decode that one.
        if img.format == "MPO":
            if img.tell() != 0:
                raise ValueError("Expected primary JPEG")
        elif (
            img.format not in ("JPEG", "PNG", "BMP") or getattr(img, "n_frames", 1) != 1
        ):
            raise ValueError("Unsupported picture")
        if img.width * img.height > 85000000:
            raise ValueError("Unbounded image")
        return img.convert("RGB"), int(img.getexif().get(274, 1))


def photo(archive, r):
    raw = archive.read(r["member"])
    assert c.digest(raw) == r["source"]
    img, turn = picture(raw)
    assert (
        list(img.size) == r["size"]
        and ink.visual_hash(img) == r["rgb"]
        and turn == r["orientation"]
    )
    return img


def donors(rows):
    n = len(rows)
    for i, r in enumerate(rows):
        for k in range(1, n):
            j = (i + k) % n
            if rows[j]["language"] == r["language"] and rows[j]["rgb"] != r["rgb"]:
                r["donor"] = j
                break
        else:
            raise ValueError("No exchange source")


def encoded(item, img, packet, turn, member, split, index):
    q = item["question"]
    if not isinstance(q, str) or not q.strip():
        raise ValueError("Invalid request")
    full = ask(q).picture()
    short = ask(q, True).picture()
    row = dict(
        id=item["question_id"],
        question=q,
        language=language(q),
        image=packet["image"],
        image_id=packet["id"],
        member=member,
        source=packet["source"],
        rgb=packet["rgb"],
        size=list(img.size),
        orientation=turn,
        split=split,
        ordinal=index,
        print=ink.visual_hash(full),
        compact=ink.visual_hash(short),
        natural=ink.supported(q + shared_reader.SUFFIX),
    )
    if split == "train":
        row.update(target=item["answer"], rectangle=item["evidence"])
    return row


def inventory(split, held):
    ro = projection(edition.original(split + ".json").read_bytes(), split)
    assert len(ro) == (4000 if split == "test" else 17047)
    items = []
    with ZipFile(edition.original(split + ".zip")) as z:
        files = {v.filename for v in z.infolist() if not v.is_dir()}
        assert len(files) == len([f for f in z.infolist() if not f.is_dir()])
        assert len({r["image"] for r in ro}) == len(ro)
        assert len({r["id"] for r in ro}) == len(ro)
        for i, page in enumerate(ro):
            assert re.fullmatch(r"[0-9]+\.jpg", page["image"])
            member = split + "/" + page["image"]
            files.remove(member)
            raw = z.read(member)
            img, turn = picture(raw)
            info = dict(
                id=page["id"],
                image=page["image"],
                source=c.digest(raw),
                rgb=ink.visual_hash(img),
            )
            for item in page["annotation"]:
                row = encoded(item, img, info, turn, member, split, len(items))
                if split == "train":
                    row["held"] = info["rgb"] in held
                items.append(row)
            if (i + 1) % 1000 == 0:
                print(split, i + 1, len(items), flush=True)
    assert (
        len(items)
        == len(set(v["id"] for v in items))
        == (s.N if split == "test" else s.TRAIN)
    )
    if split == "test":
        donors(items)
    return items, len(files)


def projection_summary(rows, unused):
    return dict(
        n=len(rows),
        images=len({r["image"] for r in rows}),
        decoded=len({r["rgb"] for r in rows}),
        unused_files=unused,
        languages=dict(Counter(r["language"] for r in rows)),
        repeated=len(rows) - len({(r["rgb"], r["question"]) for r in rows}),
        max_pixels=max(r["size"][0] * r["size"][1] for r in rows),
        orientations=dict(Counter(str(r["orientation"]) for r in rows)),
        nonstandard=sum(not r["natural"] for r in rows),
        max_length=max(len(r["question"]) for r in rows),
    )


def exposures(fit):
    manifest = earlier.evidence(s.POP)
    stamp, eye = earlier.verify(pictures=False)
    keys = earlier.earlier(eye, stamp)
    for tag in earlier.POOL:
        rows = list(c.consume(earlier.inventory(tag), manifest["files"][tag]))
        assert len(rows) == manifest["counts"][tag]["n"]
        keys["earlier_" + tag] = earlier.seen(rows)
        keys["earlier_" + tag + "_questions"] = earlier.identities(rows)
    small, _meta, b = reader.roster(s.SMALL)
    keys["selection"] = earlier.seen(small)
    keys["est_source"] = earlier.seen(fit)
    keys["est_source_questions"] = earlier.identities(fit)
    keys["est_source_both"] = {(r["rgb"], c.identity(r["question"])) for r in fit}
    return keys, b | manifest["bindings"]


def attach(rows, keys):
    reports = {}
    for r in rows:
        q = c.identity(r["question"])
        r["exposure"] = []
        for k, table in keys.items():
            key = (
                (r["rgb"], q)
                if k.endswith("_both")
                else q
                if k.endswith("_questions")
                else r["rgb"]
            )
            if key in table:
                r["exposure"].append(k)
        r["exposure"].sort()
    for k, source in keys.items():
        a = [r for r in rows if k in r["exposure"]]
        reports[k] = dict(
            questions=len(a),
            photos=len({r["rgb"] for r in a}),
            distinct_source=len(source),
        )
    return reports


def bind():
    return s.bind(
        earlier.R / "source.py", reader.s.R / "source.py", c.M / "shared_reader.py"
    )


def rows(pin, split="test"):
    doc, b = s.read("sources", pin)
    assert doc["files"] == edition.pins()
    data = list(c.consume(s.W / s.PRIVATE[split], doc["private"][split]))
    expected = TEST if split == "test" else TRAIN
    assert len(data) == doc["cohorts"][split]["n"] and all(
        set(r) == expected and r["ordinal"] == i and r["split"] == split
        for i, r in enumerate(data)
    )
    return data, doc, b


def main(plan, edition_pin, proposal):
    t = s.begin("sources")
    assert (plan, edition_pin, proposal) == (s.PLAN, s.EDITION, s.PROPOSAL)
    b = bind()
    for name in edition.CODE:
        edition.original(name)
    test, k = inventory("test", set())
    fit, m = inventory("train", earlier.seen(test))
    print("projected", len(test), len(fit), flush=True)
    check = {"test": projection_summary(test, k), "train": projection_summary(fit, m)}
    assert check["test"]["languages"] == dict(zh=2530, en=1995)
    keys, more = exposures(fit)
    hits = attach(test, keys)
    assert all(set(x) == TEST for x in test) and all(set(x) == TRAIN for x in fit)
    plans = {
        tag: earlier.save_once(s.W / s.PRIVATE[tag], v)
        for tag, v in (("test", test), ("train", fit))
    }
    s.publish(
        "sources",
        t,
        b | more,
        cohorts=check,
        overlap=hits,
        held_training=sum(r["held"] for r in fit),
        private=plans,
        files=edition.pins(),
        test_references=False,
        source=dict(
            repository=edition.REPOSITORY,
            revision=edition.VERSION,
            editions=edition.RELEASE,
        ),
        versions={k: version(k) for k in ("numpy", "Pillow", "orjson")},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
