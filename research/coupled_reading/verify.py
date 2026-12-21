"""Reconcile the in-memory tuple representation with two stored JSON records."""

import json
from pathlib import Path
import sys
from math import fsum
from collections import Counter
from io import BytesIO

from PIL import Image
from radial.stream_folio import png
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import ink, exchange
from research.visual_dialogue import common as c

A = c.BASE / "coupled-reading"
D = c.BASE / "printed-address"
R = Path("research/coupled_reading")


def equal(a, b):
    # Serialized tuple-valued records always contain arrays.
    return json.dumps(
        a, sort_keys=True, ensure_ascii=False, allow_nan=False
    ) == json.dumps(b, sort_keys=True, ensure_ascii=False, allow_nan=False)


def main(pin):
    t = c.start()
    f = A / "same.json"
    source = c.read(f, pin)
    b = source["bindings"] | {str(f): pin}
    c.verify(b)
    old = c.read(D / "product.json", b[str(D / "product.json")])
    plan = c.read(D / "examples.json", b[str(D / "examples.json")])
    assert source["passed"] and source["warm"]["restoration"]["restored"]
    b.update(c.pins([R / "verify.py", c.M / "surface.py"]))
    counts = Counter()
    raw = source["measurements"]
    assert len(plan["examples"]) == len(raw["items"]) == 24
    lex = lexicon()
    for query in plan["examples"]:
        key = query["key"]
        x = raw["items"][key]
        y = old["items"][key]
        cmp = raw["earlier"][key]
        assert all(cmp[k] for k in ("box", "source", "crop"))
        if not cmp["answer"]:
            counts["record_flags"] += 1
        assert (
            x["source"] == y["source"]
            and x["bounds"] == y["box"]
            and x["mark"] == y["mark"]
        )
        assert equal(x["answer"], y["reply"]) and x["answer"] == y["reply"]
        counts["equal_after_json"] += 1
        d = x["answer"]
        transient = dict(
            d,
            feedback=tuple(d["feedback"]),
            boundaries=list(map(tuple, d["boundaries"])),
        )
        assert equal(transient, d) and (transient == y["reply"]) == cmp["answer"]
        orig = ink.photo((D / "sources" / (query["image"] + ".jpg")).read_bytes())
        assert ink.visual_hash(orig) == x["source"]
        for k, mark in (("response", "answer"), ("crop", "word")):
            folder = D / "examples" / key
            packet = folder / (mark + ".eqg")
            probe = folder / (mark + ".png")
            assert old["files"][str(packet)] == x[k] == c.sha(packet)
            b[str(packet)] = x[k]
            strip = Carrier.receive(lex, packet.read_bytes()).ink
            if k == "response":
                assert strip.fingerprint == d["visible"]
                display = exchange.preview(strip)
            else:
                assert len(strip) == 1 and strip.cells[0].digest == y["mark"]
                pix = strip.cells[0].original()
                actual = orig.crop(tuple(x["bounds"])).convert("RGBA")
                assert pix.size == actual.size and pix.tobytes() == actual.tobytes()
                display = png(pix)
            b[str(probe)] = old["files"][str(probe)]
            assert c.digest(display) == c.sha(probe) == old["files"][str(probe)]
            with Image.open(BytesIO(display)) as image:
                image.verify()
            counts[k + "_packet_and_preview"] += 1
    keys = [q["key"] for q in plan["examples"]]
    rows = raw["samples"]
    assert len(rows) == 3 * len(keys)
    for n, r in enumerate(rows):
        i, j = divmod(n, len(keys))
        assert (
            r["loop"] == i
            and r["key"] == keys[j]
            and r["first"] == ("two" if (i + j) % 2 else "shared")
        )
        assert r["two"] > 0 and r["shared"] > 0
    for i, record in enumerate(raw["passes"] + [raw["total"]]):
        v = rows if i == 3 else rows[i * 24 : (i + 1) * 24]
        a = fsum(z["two"] for z in v)
        h = fsum(z["shared"] for z in v)
        assert (
            max(
                abs(record[n] - k)
                for n, k in (("separate_s", a), ("shared_s", h), ("speed", a / h))
            )
            < 1e-10
        )
    c.verify(b)
    result = dict(
        stage="verify",
        same=pin,
        bindings=b,
        counts=dict(counts),
        verified=True,
        cost=c.cost(t),
        times=raw["total"],
        passes=raw["passes"],
        note="The original flag compared a live tuple with a JSON list before conversion. The serialized records and original EQG packets agree.",
    )
    print(counts, c.save(A / "verify.json", result), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
