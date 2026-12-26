"""Authenticate all source sheets, histories and returns before reading references."""

from collections import Counter
from io import BytesIO
from zipfile import ZipFile
import sys

from PIL import Image
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import ink, ink_spacing, reading
from research.visual_dialogue import common as c, responses
from research.ink_prediction import emit
from . import study as s, project, write

LEDGER = s.W / "answers.jsonl.gz"


def sources(cache):
    seen = set()
    originals = project.sources()
    shift = project.donors(originals)
    cells = 0

    def raw(z, h, ext):
        key = h + ext
        data = z.read(key)
        seen.add(key)
        assert c.digest(data) == h
        return data

    with ZipFile(cache.sheets) as z:
        for i, (x, turn) in enumerate(zip(originals, cache.turns, strict=True)):
            assert turn["row"] == i and all(
                x[k] == turn[k] for k in ("id", "task", "subset", "family", "genre")
            )
            packet = raw(z, turn["source"], ".eqg")
            marks = reading.opaque(packet)
            assert (
                marks == reading.spelled(x["page"])
                and marks.fingerprint == turn["fingerprint"]
            )
            assert (
                len(marks) == turn["cells"]
                and Carrier.make(lexicon(), marks).payload == packet
            )
            assert turn["donor"] == shift[i]
            cells += len(marks)
            for key in s.VIEWS:
                focus = turn["images"][key]
                (p,) = turn["variants"][key]["planes"]
                assert p["n"] == focus["n"] and (
                    len(turn["variants"][key]["ids"]) <= 4096
                )
                if key == "exchange":
                    donor = cache.turns[shift[i]]
                    assert (
                        focus == donor["images"]["close"]
                        and turn["variants"][key] == donor["variants"]["close"]
                    )
                    continue
                with Image.open(BytesIO(raw(z, focus["png"], ".png"))) as img:
                    assert list(img.size) == focus["size"]
                    if key in ("close", "grid"):
                        cuts = c.orjson.loads(raw(z, focus["cuts"], ".json"))
                        assert cuts["positions"] == p["n"] and cuts["close"] == (
                            key == "close"
                        )
                        assert ink_spacing.checked(img, cuts) == marks
                        src = project.rgb(img)
                    else:
                        src = (
                            ink.snapshot(marks)
                            if key == "default"
                            else reading.channel(marks).picture()
                        )
                        assert (
                            img.mode == "RGB"
                            and img.size == src.size
                            and img.tobytes() == src.tobytes()
                        )
                    assert ink.visual_hash(src) == p["rgb"]
        assert len(seen) == len(z.namelist()) and seen == set(z.namelist())
    return cells


def turns(cache, result):
    assert result["stamp"] == write.stamp("original", result["bindings"])
    for i, meta in zip(
        range(0, len(cache.seq), write.PART), result["parts"], strict=True
    ):
        part = cache.seq[i : i + write.PART]
        emit.validate(meta, part, i, result["stamp"])
        root = write.directory(i)
        assert c.read(root / "part.json") == meta
        rows = iter(c.consume(root / emit.ITEMS, meta["files"][emit.ITEMS]))
        seen = set()
        with ZipFile(c.check(root / emit.PACKETS, meta["files"][emit.PACKETS])) as z:
            for at, group in enumerate(part, i):
                for call in group:
                    item = next(rows)
                    turn = cache.turns[call.i]
                    addr = emit.address(turn, call, at)
                    assert all(item[k] == v for k, v in addr.items())
                    answer = responses.replay(z, item, seen)
                    assert item["record"]["valid"] == answer.complete
                    assert item["record"]["text"] == answer.text
                    yield item
            assert (
                next(rows, None) is None
                and len(seen) == len(z.namelist()) == meta["assets"]
            )
            assert set(z.namelist()) == {h + ".eqg" for h in seen}


def walk(result, cache):
    out = {}
    for entry in turns(cache, result):
        address = (entry["row"], entry["view"])
        if address in out:
            raise ValueError("Repeated condition")
        out[address] = entry
    assert len(out) == s.TOTAL
    for i in range(429):
        for key in s.VIEWS:
            yield out[i, key]


def main(pin):
    t = s.begin("sealed")
    gen = s.read("write", pin)
    data = s.read("data", gen["data"])
    b = gen["bindings"] | s.bind(s.path("write"), s.R / "seal.py")
    with project.Cache(data) as cache:
        cells = sources(cache)
        table = list(walk(gen, cache))
    h = c.rows(LEDGER, table)
    s.publish(
        "sealed",
        t,
        b,
        write=pin,
        data=gen["data"],
        ledger=h,
        source_cells=cells,
        total=len(table),
        stops=Counter(x["record"]["stop"] for x in table),
        decisions=sum(len(x["record"]["boundaries"]) for x in table),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
