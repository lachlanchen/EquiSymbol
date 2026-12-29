"""Verify every delivered rectangle against the input image at the selected address."""

from base64 import b64encode
from collections import Counter
import json
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image
from radial.stream_folio import Glyph
from equisymbol.visual_dialogue import reading, print_run
from equisymbol.reading_on import lens
from . import study as s, write
from .study import c

FILE = "observations.gz"


def key(mark):
    if (mark.width, mark.height) != (32, 32):
        # No reference can contain a non-128-byte address.
        return b"other-size" + bytes.fromhex(mark.digest)
    picture = Image.alpha_composite(
        Image.new("RGBA", (32, 32), "white"), mark.original().convert("RGBA")
    )
    return np.packbits(np.asarray(picture.convert("L")) < 128).tobytes()


def check(wire, payload, case, scene, stamp, known):
    row, tapes, images = case
    assert wire["model"] == stamp
    assert wire["task"] == "compose" and set(wire["fields"]) == set(s.FIELDS)
    assert wire["limit"] == 96 and wire["stop"] in ("cap", "eos")
    assert len(wire["trace"]) == 1 + wire["length"] <= 97
    assert wire["trace"][-1]["kind"] == wire["stop"]
    if wire["stop"] == "cap":
        assert wire["length"] == 96
    photos = dict(zip(s.FIELDS, map(s.image, images), strict=True))
    fields = {}
    boxes = {}
    for name, image, tape, measured in zip(
        s.FIELDS, images, tapes, row["views"]["colour"], strict=True
    ):
        info = wire["fields"][name]
        pic = s.image(payload[name + ".png"])
        cells = reading.opaque(payload[name + ".eqg"])
        rects = info["boxes"]
        assert cells == print_run.recover(pic, rects)
        if scene == "anonymous":
            assert cells == reading.opaque(tape) and info["form"] == "glyphs"
        else:
            assert pic == photos[name]
            if scene == "registered":
                assert info["registration"] == measured["location"]
                if measured["location"]["status"] == "ready":
                    assert rects == measured["boxes"] and info["form"] == "registered"
                else:
                    assert info["form"] == "image"
            else:
                assert info["form"] == "image"
        fields[name] = cells.cells
        boxes[name] = rects
    stream = reading.opaque(payload["answer.eqg"])
    steps = wire["trace"][:-1]
    assert len(stream) == wire["length"]
    assert stream == print_run.recover(
        s.image(payload["answer.png"]), [x["rect"] for x in steps]
    )
    totals = Counter()
    bits = []
    changed = []
    for j, (action, glyph) in enumerate(zip(steps, stream.cells, strict=True)):
        assert glyph.digest == action["image"] and action["kind"] == "mark"
        op = action["op"]
        assert (
            op in ("draw", "jump", "continue")
            and 0 < action["component"] <= action["mass"] + 1e-5
        )
        if op == "draw":
            assert not action["local"] and lens.packed(glyph) in known
        else:
            which, i = action["field"], action["index"]
            assert (
                which in fields
                and 0 <= i < len(fields[which])
                and boxes[which][i] == action["box"]
            )
            assert glyph == fields[which][i]
            if scene != "anonymous":
                assert glyph == Glyph.from_image(
                    photos[which].crop(tuple(action["box"]))
                )
            if op == "continue":
                assert i > 0 and j > 0
                last = fields[which][i - 1]
                if wire["fields"][which]["form"] == "registered":
                    assert key(last) == bits[-1]
                else:
                    assert last.digest == steps[j - 1].get(
                        "outline_image", steps[j - 1]["image"]
                    )
            totals["copies"] += 1
            totals["absent_outline"] += int(key(glyph) not in known)
            totals["colour_or_size"] += int(lens.packed(glyph) is None)
        totals[op] += 1
        totals["marks"] += 1
        bits.append(key(glyph))
        if scene == "registered":
            if op != "draw" and wire["fields"][action["field"]]["form"] == "registered":
                expected = Glyph.from_image(lens.cv.expand(bits[-1])).digest
                assert expected == action["outline_image"]
                changed.append(expected != glyph.digest)
            else:
                assert action["image"] == action["outline_image"]
    totals["painted"] = sum(changed)
    display = c.digest(b"".join(bits)) if all(len(x) == 128 for x in bits) else None
    return dict(
        bits=[b64encode(x).decode() for x in bits],
        totals=dict(totals),
        display=display,
        stop=wire["stop"],
        length=len(bits),
        image=wire["hashes"]["answer.png"],
        forms=[wire["fields"][name]["form"] for name in s.FIELDS],
    )


def observations(meta, opt, table):
    known = set(map(bytes, table))
    with ZipFile(s.file(meta, write.FILES)) as z:
        files = set(z.namelist())
        assert len(files) == len(z.namelist())
        calls = iter(c.consume(s.W / write.CALLS, meta["files"][write.CALLS]))
        for i, case in enumerate(write.cases(opt)):
            row = case[0]
            arms = {}
            for arm in s.SCENES:
                call = next(calls)
                assert call["key"] == row["key"] and call["scene"] == arm
                if "error" in call:
                    assert arm != "anonymous" and call["error"]
                    record = dict(stop="rejected", error=call["error"])
                else:

                    def part(name):
                        where = call["folder"] + name
                        files.remove(where)
                        return z.read(where)

                    assert call["folder"] == f"{i:03}/{arm}/"
                    raw = part("reading.json")
                    assert c.digest(raw) == call["report"]
                    wire = json.loads(raw)
                    payload = {f: part(f) for f in wire["hashes"]}
                    assert {
                        name: c.digest(content) for name, content in payload.items()
                    } == wire["hashes"]
                    record = check(wire, payload, case, arm, meta["model"], known)
                arms[arm] = dict(ms=call["ms"], **record)
            yield dict(key=row["key"], batch=row["batch"], arms=arms)
            if (i + 1) % 16 == 0:
                print("verified", i + 1, flush=True)
        assert not files and next(calls, None) is None


def main(pin):
    t, b = s.start(
        "seal", s.path("write"), s.path("optical"), s.R / "write.py", s.R / "seal.py"
    )
    meta = s.read("write", pin)
    opt = s.read("optical", meta["optical"])
    _, table, _, _ = s.unpack(meta["audit"])
    files = {FILE: c.rows(s.W / FILE, observations(meta, opt, table))}
    records = list(c.consume(s.W / FILE, files[FILE]))
    assert len(records) == 128
    counters = {}
    for name in s.SCENES:
        arms = [r["arms"][name] for r in records]
        counts = sum((Counter(x.get("totals", {})) for x in arms), Counter())
        assert counts["copies"] + counts["draw"] == counts["marks"]
        counters[name] = dict(
            totals=dict(counts), stops=dict(Counter(x["stop"] for x in arms))
        )
    s.publish(
        "seal",
        t,
        b,
        write=pin,
        optical=meta["optical"],
        files=files,
        all_verified=True,
        requests=meta["requests"],
        counts=counters,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
